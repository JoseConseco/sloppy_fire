"""Live GPU fire: a smoke / fire solver on Blender's own GPU compute shaders, drawn live in the viewport.

Grid (voxel units, velocity in voxels per second), one step:
  emit (splat emitter surface points into a mask) -> advect velocity -> advect scalars + combustion
  -> curl -> forces (buoyancy, vorticity confinement, emitter push) -> divergence -> Jacobi pressure -> project
Scalars are packed in one RGBA32F texture: x = smoke density, y = temperature, z = fuel, w = flame.
Everything stays on the GPU; the viewport ray-marches the scalar texture inside the domain box.
"""


import math
import os
import re
import tempfile
import time

import blf
import bpy
import bpy.utils.previews
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from .live_shaders import (BLOCK, BLOCK_ROW, GROUP, PCOUNT, DEPTH_ZERO_TO_ONE, SHADERS, VIEW_FIELDS, _SHADER_CACHE, _VARIANTS, shader_for, shaders)  # noqa: F401 (SHADERS: for tools)
from .live_presets import (QUALITY, BASE, LOOK_BASE, LOOKS, CATEGORIES, PRESETS, PARTICLE_KINDS, PARTICLE_GLOWS)

LIVE_TAG = "sloppy_fire_live"  # custom property on a live domain object

SIMS = {}  # domain object name -> LiveSim
_DRAW_HANDLE = None

# ---------------------------------------------------------------- simulation
# named attributes an emitter mesh can carry, e.g. made with Geometry Nodes (Store Named Attribute). Read per emitter point:
# tf_fuel, tf_smoke, tf_heat multiply the emission (1 = as the settings say, 0 = none); tf_velocity: the speed and direction
# the gas leaves that point with (metres per second, the object's axes); tf_color: the colour of the smoke it gives off;
# tf_particles: how many sparks / embers the point gives off (1 = the panel's rate, 0 = none: bursts at a given time, only some parts)
# tf_particle_velocity: the speed and direction sparks / embers start with (m/s, object axes); tf_particle_life: x their Life
GN_ATTRS = ("tf_fuel", "tf_smoke", "tf_heat", "tf_velocity", "tf_color", "tf_particles", "tf_particle_velocity", "tf_particle_life")
_ATTR_KEY = {"FLOAT": "value", "INT": "value", "INT8": "value", "BOOLEAN": "value", "FLOAT_VECTOR": "vector", "FLOAT2": "vector",
             "FLOAT_COLOR": "color", "BYTE_COLOR": "color"}


def _corner_values(me, name, idx, loops, polys):
    """(ntri, 3, 4) values of the named attribute at the triangle corners (missing components 0), or None"""
    a = me.attributes.get(name)
    if a is None or a.domain not in ("POINT", "CORNER", "FACE") or a.data_type not in _ATTR_KEY or len(a.data) == 0:
        return None
    key = _ATTR_KEY[a.data_type]
    width = {"value": 1, "color": 4}.get(key, 2 if a.data_type == "FLOAT2" else 3)
    dtype = bool if a.data_type == "BOOLEAN" else np.int32 if a.data_type in ("INT", "INT8") else np.float32
    raw = np.empty(len(a.data) * width, dtype)
    a.data.foreach_get(key, raw)
    vals = np.zeros((len(a.data), 4), np.float32)
    vals[:, :width] = raw.reshape(-1, width)
    if a.domain == "POINT":
        return vals[idx]
    if loops is None:                                      # edges / points: only point attributes
        return None
    if a.domain == "CORNER":
        return vals[loops]
    return np.repeat(vals[polys][:, None, :], 3, axis=1)


EMITTER_TYPES = ("MESH", "CURVE", "FONT", "SURFACE", "POINTCLOUD")   # objects that can burn: meshes, curves, text, surfaces, point clouds


def _mesh_key(me):
    if isinstance(me, bpy.types.PointCloud):
        return (len(me.points),)
    return (len(me.vertices), len(me.loops), len(me.polygons), len(me.edges))


def _eval_tris(o, deps, attrs=False, topo=False):
    """(ntri, 3, 3) triangles of the evaluated mesh (modifiers, shape keys, armature), in the object's local space.
    attrs: returns (triangles, {name: (ntri, 3, 4)} of the GN_ATTRS the mesh has, topology), topology = with topo,
    (mesh key, vertex, loop, polygon index of each triangle corner) for _read_points, else None"""
    ev = o.evaluated_get(deps)
    if ev.type == "POINTCLOUD":                            # points: each one a "triangle" (a, a, a)
        pc = ev.data
        co = np.empty(len(pc.points) * 3, np.float32)
        pc.attributes["position"].data.foreach_get("vector", co)
        idx = np.repeat(np.arange(len(pc.points), dtype=np.int32)[:, None], 3, axis=1)
        tl = co.reshape(-1, 3)[idx]
        if not attrs:
            return tl
        att = {n: v for n in GN_ATTRS if (v := _corner_values(pc, n, idx, None, None)) is not None}
        return tl, att, (_mesh_key(pc), idx, None, None) if topo else None
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        nt = len(me.loop_triangles)
        idx = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", idx)
        idx = idx.reshape(-1, 3)
        if nt == 0 and len(me.vertices):                   # no faces: a curve, edges, loose vertices -> (a, b, b) / (a, a, a)
            ne = len(me.edges)
            if ne:
                ev_ = np.empty(ne * 2, np.int32)
                me.edges.foreach_get("vertices", ev_)
                ev_ = ev_.reshape(-1, 2)
                idx = np.stack([ev_[:, 0], ev_[:, 1], ev_[:, 1]], axis=1)
            else:
                idx = np.repeat(np.arange(len(me.vertices), dtype=np.int32)[:, None], 3, axis=1)
            tl = co.reshape(-1, 3)[idx]
            if not attrs:
                return tl
            att = {n: v for n in GN_ATTRS if (v := _corner_values(me, n, idx, None, None)) is not None}
            return tl, att, (_mesh_key(me), idx, None, None) if topo else None
        tl = co.reshape(-1, 3)[idx]
        if not attrs:
            return tl
        att, tp = {}, None
        has = any(me.attributes.get(n) is not None for n in GN_ATTRS)
        if has or (topo and nt):
            loops = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", loops)
            loops = loops.reshape(-1, 3)
            polys = np.empty(nt, np.int32)
            me.loop_triangles.foreach_get("polygon_index", polys)
            if topo:
                tp = (_mesh_key(me), idx, loops, polys)
            for n in GN_ATTRS if has else ():
                v = _corner_values(me, n, idx, loops, polys)
                if v is not None:
                    att[n] = v
        return tl, att, tp
    finally:
        ev.to_mesh_clear()


def _read_points(o, deps, cache, u, v):
    """Fast path for a deforming emitter whose topology did not change: only the vertex positions and the attributes
    at the sampled triangles' corners (cache = (mesh key, vertex, loop, polygon index of those corners)).
    Returns (points (n, 3), {name: (n, 3, 4)}) or None when the mesh changed (sample it again)"""
    ev = o.evaluated_get(deps)
    if ev.type not in ("MESH", "POINTCLOUD") or cache is None:
        return None
    me = ev.data
    key, vi, li, pi = cache
    if _mesh_key(me) != key:
        return None
    if ev.type == "POINTCLOUD":
        co = np.empty(len(me.points) * 3, np.float32)
        me.attributes["position"].data.foreach_get("vector", co)
    else:
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
    t = co.reshape(-1, 3)[vi]
    pts = t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, None] + (t[:, 2] - t[:, 0]) * v[:, None]
    att = {}
    for n in GN_ATTRS:
        a = _corner_values(me, n, vi, li, pi)
        if a is not None:
            att[n] = a
    return pts, att


def _point_attrs(att, tri, u, v):
    """Per point: (fuel, smoke, heat, particles), (velocity xyz, has), (colour rgb, has), (particle velocity xyz, has),
    (particle life x, 0, 0, 0) from the attributes of its triangle"""
    n = len(tri)
    pat, pvel, pcol, ppv = np.ones((n, 4), np.float32), np.zeros((n, 4), np.float32), np.zeros((n, 4), np.float32), np.zeros((n, 4), np.float32)
    plife = np.zeros((n, 4), np.float32)
    plife[:, 0] = 1.0
    if n == 0:
        return pat, pvel, pcol, ppv, plife
    if "tf_particle_velocity" in att:
        ppv[:, :3], ppv[:, 3] = _bary(att["tf_particle_velocity"], tri, u, v)[:, :3], 1.0
    if "tf_particle_life" in att:
        plife[:, 0] = np.maximum(_bary(att["tf_particle_life"], tri, u, v)[:, 0], 0.0)
    for i, name in enumerate(("tf_fuel", "tf_smoke", "tf_heat", "tf_particles")):
        if name in att:
            pat[:, i] = np.maximum(_bary(att[name], tri, u, v)[:, 0], 0.0)
    if "tf_velocity" in att:
        pvel[:, :3], pvel[:, 3] = _bary(att["tf_velocity"], tri, u, v)[:, :3], 1.0
    if "tf_color" in att:
        pcol[:, :3], pcol[:, 3] = _bary(att["tf_color"], tri, u, v)[:, :3], 1.0
    return pat, pvel, pcol, ppv, plife


def _tri_area(tl, o, voxel=None):
    """Sampling weight of each triangle: its area. Edges (a, b, b) by length, points (a, a, a) the same each, as if they were
    a strip / patch one voxel wide (voxel: metres)"""
    tw = tl @ np.array(o.matrix_world.to_3x3(), np.float32).T          # world size counts, not local
    area = 0.5 * np.linalg.norm(np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0]), axis=1)
    if voxel is not None and len(area) and not area.any():
        ln = np.linalg.norm(tw[:, 1] - tw[:, 0], axis=1)
        area = np.where(ln > 0.0, ln * voxel * 0.5, voxel * voxel * 0.5).astype(np.float32)
    return area


def _sample_tris(area, count, rng, tl=None):
    """count area-weighted random (triangle, u, v). tl: edges given as (a, b, b) get points spread evenly along them"""
    tri = rng.choice(len(area), size=count, p=area / area.sum())
    u, v = rng.random((2, count)).astype(np.float32)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    if tl is not None and len(tl) and not (np.abs(tl[:, 2] - tl[:, 1]) > 0).any():   # edges: u + v -> even along a..b
        u, v = (u + v) ** 2, np.zeros_like(v)
    return tri, u, v


def _bary(tl, tri, u, v):
    t = tl[tri]
    return t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, None] + (t[:, 2] - t[:, 0]) * v[:, None]


def _deforms(o):
    """Can the object's shape change over time (modifiers: armature, geometry nodes..., or shape keys)?"""
    return bool(o.modifiers) or getattr(getattr(o, "data", None), "shape_keys", None) is not None


def _corners(tp, tri):
    """(mesh key, vertex, loop, polygon index) of the corners of the sampled triangles only"""
    if tp is None or len(tri) == 0:
        return None
    key, idx, loops, polys = tp
    return key, idx[tri], loops[tri], polys[tri]


class _Surface:
    """Random points on the surfaces of some objects, kept as (triangle, u, v), so a deforming mesh can move them along"""

    def __init__(self, objs, voxel, seed=1):
        self.rng = np.random.default_rng(seed)
        self.voxel = voxel
        deps = bpy.context.evaluated_depsgraph_get()
        per, atts = [], []
        tops = []
        for o in objs:
            tl, att, tp = _eval_tris(o, deps, attrs=True, topo=_deforms(o))
            per.append((tl, _tri_area(tl, o, voxel)))
            atts.append(att)
            tops.append(tp)
        total = sum(float(a.sum()) for _tl, a in per)
        count = int(np.clip(total / (voxel * voxel) * 6, 4000, 600000)) if total > 0 else 0   # ~6 points per voxel patch
        pts, own, self.tri, self.u, self.v, self.ntri, pa = [], [], [], [], [], [], []
        self.has_attr = [bool(att) for att in atts]
        self.attr_names = [sorted(att) for att in atts]          # shown in the Emitters box
        for k, (tl, a) in enumerate(per):
            n = int(round(count * float(a.sum()) / total)) if total > 0 else 0
            if n == 0 or len(tl) == 0:
                tri = np.zeros(0, int)
                u = v = np.zeros(0, np.float32)
            else:
                tri, u, v = _sample_tris(a, n, self.rng, tl)
            pts.append(_bary(tl, tri, u, v) if len(tri) else np.zeros((0, 3), np.float32))
            pa.append(_point_attrs(atts[k], tri, u, v))
            own.append(np.full(len(tri), k))
            self.tri.append(tri)
            self.u.append(u)
            self.v.append(v)
            self.ntri.append(len(tl))
        self.cache = [_corners(tp, tri) for tp, tri in zip(tops, self.tri)]
        self.points = np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 3), np.float32)
        self.owner = np.concatenate(own) if own else np.zeros(0, int)
        self.pat, self.pvel, self.pcol, self.ppv, self.plife = ((np.concatenate([x[j] for x in pa]) if pa else np.zeros((0, 4), np.float32))
                                                                for j in range(5))
        self.stamps = {}

    @property
    def any_attr(self):
        return any(self.has_attr)

    def refresh(self, names, points):
        """Move the points of deforming objects to their current shape. points: the array the surface points start
        (the first len(self.owner) rows), changed in place"""
        deps = None
        for k, name in enumerate(names):
            o = bpy.data.objects.get(name)
            if o is None or not _deforms(o) or len(self.tri[k]) == 0:
                continue
            stamp = (bpy.context.scene.frame_current, _GEOM_STAMP.get(name, 0))
            if self.stamps.get(name) == stamp:
                continue
            self.stamps[name] = stamp
            deps = deps or bpy.context.evaluated_depsgraph_get()
            rows = np.flatnonzero(self.owner == k)
            fast = _read_points(o, deps, self.cache[k], self.u[k], self.v[k])
            if fast is not None:                              # same topology: only what the points sit on
                points[rows], att = fast
                tri = np.arange(len(rows))
            else:
                tl, att, tp = _eval_tris(o, deps, attrs=True, topo=True)
                if len(tl) == 0:
                    continue
                if len(tl) != self.ntri[k]:                   # the topology changed: sample again
                    self.tri[k], self.u[k], self.v[k] = _sample_tris(_tri_area(tl, o, self.voxel), len(self.tri[k]), self.rng, tl)
                    self.ntri[k] = len(tl)
                self.cache[k] = _corners(tp, self.tri[k])
                points[rows] = _bary(tl, self.tri[k], self.u[k], self.v[k])
                tri = self.tri[k]
            self.has_attr[k] = bool(att)                      # attributes can come and go (a node tree being edited)
            self.attr_names[k] = sorted(att)
            self.pat[rows], self.pvel[rows], self.pcol[rows], self.ppv[rows], self.plife[rows] = _point_attrs(att, tri, self.u[k], self.v[k])


_GEOM_STAMP = {}   # object name -> count of geometry updates seen (edits, posing an armature)
_BOX_EDIT_T = [0.0]   # when a live domain's geometry last changed: the grid is rebuilt once dragging stops
_BOX_GIZMO_USED = [False]   # the box handles moved a side: one undo step when the drag ends


@bpy.app.handlers.persistent
def _geom_update(scene, depsgraph):
    n = len(bpy.data.objects)
    if n != _LINKS_N[0] or _emitter_gone():                      # objects came or went: a deleted emitter, a duplicated fire
        _LINKS_N[0] = n
        _links_soon()
    for u in depsgraph.updates:
        if u.is_updated_geometry and isinstance(u.id, bpy.types.Object):
            _GEOM_STAMP[u.id.name] = _GEOM_STAMP.get(u.id.name, 0) + 1
            if u.id.name in SIMS:
                _BOX_EDIT_T[0] = time.monotonic()
                if not bpy.app.timers.is_registered(_box_check):
                    bpy.app.timers.register(_box_check, first_interval=0.05)


def _box_key(domain):
    return tuple(round(v, 5) for c in domain.bound_box for v in c)


def _box_check():
    """The user edited a live domain's box (Edit Mode, the box gizmo): rebuild the grid for the new box and keep that box from now on"""
    if time.monotonic() - _BOX_EDIT_T[0] < 0.25:                 # still dragging: wait (a new grid on every mouse move is slow)
        return 0.1
    try:
        s = bpy.context.scene.sloppy_fire
        for name, sim in list(SIMS.items()):
            dom = bpy.data.objects.get(name)
            if dom is None or dom.mode == "EDIT" or isinstance(sim, _BakedView):
                continue
            if sim.box_key not in (None, _box_key(dom)):
                dom[LIVE_TAG + "_manual_box"] = True
                new_sim(dom, s)
                _ensure_draw_handler()
                _redraw()
        if _BOX_GIZMO_USED[0]:                                       # a handle drag ended: make it undoable
            _BOX_GIZMO_USED[0] = False
            win = bpy.context.window_manager.windows[0] if bpy.context.window_manager.windows else None
            if win:
                with bpy.context.temp_override(window=win):
                    bpy.ops.ed.undo_push(message="Move Fire Box Side")
    except Exception as e:                                       # never let a timer raise
        print("Sloppy Fire box check:", e)
    return None


def _volume_points(objs, voxel, seed=3):
    """Random points inside closed meshes (local space): ~2 per voxel, inside = the nearest surface faces away"""
    from mathutils.bvhtree import BVHTree

    rng = np.random.default_rng(seed)
    deps = bpy.context.evaluated_depsgraph_get()
    pts, owners = [], []
    for k, o in enumerate(objs):
        ev = o.evaluated_get(deps)
        try:
            bvh = BVHTree.FromObject(ev, deps)
        except (TypeError, ValueError, RuntimeError):         # point clouds and the like: no inside
            continue
        bb = np.array([list(c) for c in o.bound_box], np.float32)
        lo, hi = bb.min(0), bb.max(0)
        size_w = (hi - lo) * np.array(o.matrix_world.to_scale(), np.float32)
        count = int(np.clip(np.prod(np.maximum(size_w, voxel)) / voxel ** 3 * 2, 500, 150000 // max(1, len(objs))))
        cand = lo + rng.random((count, 3), dtype=np.float32) * (hi - lo)
        keep = []
        for q in cand:
            hit = bvh.find_nearest(Vector(q))
            if hit[0] is not None and (Vector(q) - hit[0]).dot(hit[1]) < 0.0:
                keep.append(q)
        if keep:
            pts.append(np.array(keep, np.float32))
            owners.append(np.full(len(keep), k))
    if not pts:
        return np.zeros((0, 3), np.float32), np.zeros(0, int)
    return np.concatenate(pts), np.concatenate(owners)


_EMIT_DEFAULT = (1.0, 1.0, 1.0, 1.0)


def _emit_mods(names, frame):
    """(len(names), 4) multipliers of (fuel, smoke, heat, particles) from each emitter's own settings (all 0 outside its
    frames), or None while every emitter is at the defaults: then the plain emitter path is used, as before"""
    rows, plain = [], True
    for n in names:
        e = getattr(bpy.data.objects.get(n), "sloppy_fire_emitter", None)
        if e is None:
            rows.append(_EMIT_DEFAULT)
            continue
        m = (e.fuel, e.smoke, e.heat, e.particles)
        if e.use_frames:
            plain = False
            if not e.frame_start <= frame <= e.frame_end:
                m = (0.0, 0.0, 0.0, 0.0)
        plain = plain and m == _EMIT_DEFAULT
        rows.append(m)
    return None if plain else np.array(rows, np.float32).reshape(-1, 4)


def _new_tex(size, format):
    """An empty grid, cleared: a new texture holds whatever was in that video memory before"""
    t = gpu.types.GPUTexture(size, format=format)
    t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if format.startswith("RGBA") else (0.0,))
    return t


def _seed_offset(seed):
    """Seed -> how far along the noises it looks (0 for seed 0: the fire as the preset made it)"""
    return (seed * 0.6180339887) % 1.0 * 211.0 + 3.0 if seed else 0.0


BLOCKS_MIN = 5e6       # Skip Empty Space: voxels of the smoke grid from which it pays off (below, planning costs more than it saves)


def _grow(a):
    """A 3D array where every cell has the largest value of its 3 x 3 x 3 neighbourhood"""
    a = a.copy()
    for ax in range(3):
        b = np.moveaxis(a, ax, 0)
        c = b.copy()
        np.maximum(b[1:], c[:-1], out=b[1:])
        np.maximum(b[:-1], c[1:], out=b[:-1])
    return a


class LiveSim:
    # state that is not there from the start (also for _BakedView, which has no simulation)
    act = None             # Skip Empty Space: the blocks (z, y, x) this step works on; None: every cell
    act_tex = None         # the same as a list for the shaders: (texture, rows)
    occ = None             # the blocks that held gas after the last step; None: not known
    block_speed = None     # the fastest flow in every block, at the start of the step
    pts_blocks = None      # (pts_vox, the blocks with emitter points)
    mask_from = None       # the emitter points the mask was made from
    solid_used = True      # the solid grid has something in it
    view = "scal"          # the texture the viewport and the bake show: 'scal', or a filtered copy
    filter_key = None      # (frame, filter settings) the filtered copy was made for
    light_key = None
    box_key = None
    follow_target = None   # Follow Emitters: the name of the object followed
    pts_vox = None         # the emitter points of the last upload, in voxels
    eddy_rng = None        # Eddies force: its random numbers, made at the first use
    zact = 0               # Adaptive Height: layers of the box in use
    h = 1                  # Fine Smoke: a flow cell is h x h x h smoke voxels (1: one grid for both)
    cmove = None           # moving colliders: where their points were, where they go, their velocity (see _collider_motion)
    cpts_vox = None        # the collider points of the last upload, in voxels

    def __init__(self, domain, emitters, s, colliders=()):
        self.domain_name = domain.name
        self.emitter_names = [o.name for o in emitters]
        self.collider_names = [o.name for o in colliders]
        bb = [Vector(c) for c in domain.bound_box]
        self.bmin = Vector((min(c.x for c in bb), min(c.y for c in bb), min(c.z for c in bb)))
        self.bsize = Vector((max(c.x for c in bb), max(c.y for c in bb), max(c.z for c in bb))) - self.bmin
        self.box_key = _box_key(domain)
        longest = max(self.bsize)
        res = s.live_resolution
        if s.live_fire_size_lock and s.live_fire_size > 0.0:
            # Lock Fire Size: the voxels keep their size, so a larger box gets more of them (up to GRID_MAX along the longest side)
            res = min(GRID_MAX, res * _box_length(domain) / s.live_fire_size)
        # Fine Smoke: the smoke and the fire at twice the Resolution, the flow (velocity, pressure) at the Resolution
        self.h = 2 if s.live_fine_smoke else 1
        self.Nc = tuple(max(8, int(round(res * d / longest / GROUP)) * GROUP) for d in self.bsize)   # the flow grid
        self.N = tuple(n * self.h for n in self.Nc)                                                  # the smoke grid
        self.Nf = tuple(float(n) for n in self.N)
        self.Ncf = tuple(float(n) for n in self.Nc)
        vox = min(self.bsize[i] / self.N[i] for i in range(3)) * max(domain.matrix_world.to_scale())
        self.vox = vox
        self.seed = int(s.live_seed)
        self.surf = _Surface(emitters, vox, seed=1 + self.seed * 101)
        masks = _objs(domain, "masks")                   # objects that erase the smoke inside them
        self.mask_names = [o.name for o in masks]
        if masks:
            ms = _Surface(masks, vox, seed=6)
            vp, vo = _volume_points(masks, vox, seed=8)
            self.mpoints_local, self.mpoints_owner = np.concatenate([ms.points, vp]), np.concatenate([ms.owner, vo])
        self.attr_live = None                      # (fuel/smoke/heat/particles, velocity, colour) of the uploaded points, when emitters carry attributes
        self.spawn_rng = np.random.default_rng(5 + self.seed * 101)
        self.csurf = _Surface(colliders, vox, seed=2) if colliders else None
        self.cpoints_local, self.cpoints_owner = (self.csurf.points, self.csurf.owner) if colliders else (None, None)
        self.tex = {}
        self.frame = 0
        self.time = 0.0
        self.light_key = None
        self._uploads = {}                               # emitter / collider points already on the GPU: key -> (what they were made from, result)
        self.eddy_state = {}                             # Eddies force: object name -> its eddies
        self.pcursor, self.pfrac = {}, {}          # per particle system: next index to spawn, fraction of a particle carried over
        self.shift = [0, 0, 0]                     # follow domain: voxels the box moved since the start
        self.follow_offset = None                  # follow domain: box position - emitters' centre, at the start
        self.half = bool(s.live_half_precision)
        self.wrote = {}                            # Skip Empty Space: id of a smoke grid -> (the texture, the blocks written in it)
        self.occ_ok = False                        # the occupancy texture is that of the last step
        self._emit_points(s, emitters)
        self._alloc()

    def _emit_points(self, s, emitters=None):
        """The points the fuel comes from, for Emit From and Solid Emitters. Made again when either changes (step), so they apply
        to the running fire without a restart"""
        if emitters is None:
            emitters = [bpy.data.objects.get(n) for n in self.emitter_names]
            if None in emitters:                         # an emitter is gone: keep the points (the next restart drops it)
                self.emit_key = (s.live_emit_from, bool(s.live_solid_emitter))
                return
        self.points_local, self.points_owner = self.surf.points.copy(), self.surf.owner.copy()
        if s.live_emit_from == "VOLUME":                 # inside the mesh too
            vp, vo = _volume_points(emitters, self.vox, seed=3 + self.seed * 101)
            self.points_local = np.concatenate([self.points_local, vp])
            self.points_owner = np.concatenate([self.points_owner, vo])
        self.solid_emit = bool(s.live_solid_emitter)
        if self.solid_emit:                              # Solid Emitters: the inside is a wall, fuel from just outside it
            vp, vo = _volume_points(emitters, self.vox, seed=4)
            self.spoints_local = np.concatenate([self.surf.points, vp])
            self.spoints_owner = np.concatenate([self.surf.owner, vo])
        self.emit_key = (s.live_emit_from, self.solid_emit)
        for k in ("pts", "spts"):
            self._uploads.pop(k, None)

    def nref(self, s):
        """Voxels along the length that sizes and forces are measured against: the box's longest side, or the locked Fire Size"""
        n = max(self.Nf)
        dom = bpy.data.objects.get(self.domain_name)
        if s.live_fire_size_lock and s.live_fire_size > 0.0 and dom:
            return n * s.live_fire_size / max(_box_length(dom), 1e-6)
        return n

    def _size(self, k):
        """The size of grid k: the flow grids have the flow's (Fine Smoke: half), the lighting half the smoke's"""
        if k in FLOW_GRIDS:
            return self.Nc
        return tuple((v + 1) // 2 for v in self.N) if k in ("light", "shad") else self.N

    @property
    def fsolid(self):
        """The solid cells of the flow grid"""
        return "solidc" if self.h > 1 else "solid"

    def _flow_groups(self, g):
        """The groups of a flow pass, from those of a smoke pass (the same with one grid)"""
        if self.h == 1:
            return g
        nz = min(self.Nc[2], (g[2] * GROUP + self.h - 1) // self.h)
        return ((self.Nc[0] + GROUP - 1) // GROUP, (self.Nc[1] + GROUP - 1) // GROUP, (nz + GROUP - 1) // GROUP)

    def _alloc(self):
        grids = [("vel", "RGBA32F"), ("vel2", "RGBA32F"), ("scal", "RGBA32F"), ("scal2", "RGBA32F"), ("hat", "RGBA32F"), ("velh", "RGBA32F"),
                 ("crl", "RGBA32F"), ("crl2", "RGBA32F"), ("mask", "R32F"), ("solid", "R32F"), ("nbr", "R32F"), ("div", "R32F"), ("p", "R32F"), ("p2", "R32F"),
                 ("light", "RGBA32F"), ("shad", "RGBA32F")]
        if self.h > 1:
            grids.append(("solidc", "R32F"))
        for k, fmt in grids:
            if self.half and k in HALF_GRIDS:
                fmt = fmt.replace("32F", "16F")
            t = gpu.types.GPUTexture(self._size(k), format=fmt)
            t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if fmt.startswith("RGBA") else (0.0,))
            t.filter_mode(True)
            self.tex[k] = t
        self.tex["occ"] = _new_tex(self._blocks_shape()[::-1], format="R32F")

    def _ensure_particles(self, slot=0):
        """-> texture names (positions, velocities) of particle system slot (0: the main one, 1-3: the extra ones)"""
        pp, pv = _pkeys(slot)
        if pp not in self.tex:
            for k in (pp, pv):
                t = gpu.types.GPUTexture((128, PCOUNT // 128), format="RGBA32F")
                t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
                self.tex[k] = t
        if "pimp" not in self.tex:                     # the hits of one step (all systems use it in turn); pimp3: a stand-in
            self.tex["pimp"] = _new_tex((128, PCOUNT // 128), format="RGBA32F")
            self.tex["pimp3"] = _new_tex((1, 1, 1), format="RGBA32F")
        return pp, pv

    def reset(self):
        for k, t in self.tex.items():
            t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if t.format.startswith("RGBA") else (0.0,))
        self.frame = 0
        self.time = 0.0
        self.light_key = None
        self.zact = 0
        self.act, self.act_tex, self.occ, self.mask_from, self.solid_used = None, None, None, None, True
        self._uploads.clear()                            # (the point textures were cleared too)
        self.cmove = None

    def free(self):
        self.tex.clear()

    def _groups(self):
        return tuple((n + GROUP - 1) // GROUP for n in self.N)

    def _active_groups(self, s):
        """Adaptive Height: the groups of a simulation step. Only the layers of the box from the floor up to a margin above the
        highest fire or smoke are computed; the rest is still, empty air, and stays as it is. The height only grows (until a restart)"""
        g = self._groups()
        if not s.live_adaptive or s.live_follow or s.live_closed_top:
            self.zact = self.N[2]
            return g
        nz = self.N[2]
        if self.zact >= nz:                                # the whole box is in use: nothing to look for
            return g
        if self.occ is not None:                           # Skip Empty Space knows the blocks that hold gas
            full = np.flatnonzero(self.occ.any(axis=(1, 2)))
            top = (int(full[-1]) + 1) * BLOCK if len(full) else 0
            pts = self.pts_vox
            if pts is not None and len(pts):
                top = max(top, int(pts[:, 2].max()) + 1)
            self.zact = max(self.zact, min(nz, top + max(12 * self.h, int(nz * 0.15))))
        elif self.zact == 0 or self.frame % 4 == 0:
            if "zprobe" not in self.tex:
                self.tex["zprobe"] = _new_tex((nz, 1), format="R32F")
            gpu.compute.dispatch(self._run("zprobe", samplers=[("scal", "scal")], images=[("dst", "zprobe")], N=self.Nf), (nz + 63) // 64, 1, 1)
            full = np.nonzero(np.frombuffer(self.tex["zprobe"].read(), np.float32)[:nz] > 0.004)[0]
            top = int(full[-1]) + 1 if len(full) else 0
            pts = self.pts_vox
            if pts is not None and len(pts):               # the emitters are always inside
                top = max(top, int(pts[:, 2].max()) + 1)
            self.zact = max(self.zact, min(nz, top + max(12 * self.h, int(nz * 0.15))))   # (12 flow cells)
        return g[0], g[1], (max(self.zact, 1) + GROUP - 1) // GROUP

    def _blocks_shape(self):
        return tuple((n + BLOCK - 1) // BLOCK for n in self.N[::-1])

    def _read_occ(self, s):
        """Skip Empty Space: the blocks that hold gas (written by the last step's advection), or None when it can not be used:
        something else puts gas anywhere in the box (particle trails), or the box moves"""
        self.occ = None
        if not s.live_adaptive or s.live_follow or "trail" in self.tex or "occ" not in self.tex or not self.occ_ok \
                or self.N[0] * self.N[1] * self.N[2] < BLOCKS_MIN:
            return
        shape = self._blocks_shape()
        if "vprobe" not in self.tex:
            self.tex["vprobe"] = _new_tex(shape[::-1], format="R32F")
        nb = tuple((n + GROUP - 1) // GROUP for n in shape[::-1])
        gpu.compute.dispatch(self._run("vprobe", samplers=[("vel", "vel")], images=[("dst", "vprobe")], N=self.Ncf, bs=BLOCK // self.h), *nb)
        self.occ = np.frombuffer(self.tex["occ"].read(), np.float32).reshape(shape) > 0.5      # (both read at once: one wait for the GPU)
        self.block_speed = np.frombuffer(self.tex["vprobe"].read(), np.float32).reshape(shape)

    def _emitter_blocks(self, shape):
        """The blocks with emitter points in them (worked out again only when the points change)"""
        p = self.pts_vox
        if self.pts_blocks is None or self.pts_blocks[0] is not p:
            m = np.zeros(shape, bool)
            if p is not None and len(p):
                b = np.floor(p[:, :3] / BLOCK).astype(np.int32)
                b = b[((b >= 0) & (b < np.array(shape[::-1]))).all(axis=1)]
                m[b[:, 2], b[:, 1], b[:, 0]] = True
            self.pts_blocks = (p, m)
        return self.pts_blocks[1]

    def _plan_blocks(self, s, dt, g):
        """Skip Empty Space: which blocks can hold gas after this step: those with gas now, the emitters', and all that lie within
        reach of them at the speed of the flow around each block. Everywhere else the gas stays exactly 0, so nothing is computed"""
        self.act = self.act_tex = None
        if self.occ is None:
            return
        shape = self._blocks_shape()
        src = self.occ | self._emitter_blocks(shape)
        v = self.block_speed
        wind = max(abs(s.live_wind[i]) / max(self.voxel_size()[i], 1e-9) for i in range(3))
        v = np.maximum(_grow(v), wind)
        reach = np.ceil((np.nan_to_num(v, nan=1e6, posinf=1e6) * dt * 1.05 + 3.0 + max(s.live_filter_dilate, 0)) / BLOCK)   # blocks (+ 3 voxels: the splat, blending)
        act, grown = src.copy(), src
        for r in range(1, max(shape) + 1):
            near = reach >= r
            if not near.any():
                break
            grown = _grow(grown)
            act |= grown & near
            if grown.all():
                break
        if act.mean() > 0.7:                                 # nearly the whole box: the plain way is as fast
            return
        self.act, self.act_tex = act, self._block_list(act)

    def _block_list(self, act):
        """-> (texture, rows): one texel (x, y, z, 1) per block, w = 0 past the end"""
        idx = np.argwhere(act)[:, ::-1]
        rows = max(1, (len(idx) + BLOCK_ROW - 1) // BLOCK_ROW)
        buf = np.zeros((rows * BLOCK_ROW, 4), np.float32)
        buf[: len(idx), :3] = idx
        buf[: len(idx), 3] = 1.0
        return gpu.types.GPUTexture((BLOCK_ROW, rows), format="RGBA32F", data=gpu.types.Buffer("FLOAT", buf.size, buf.ravel())), rows

    def _smoke_pass(self, name, samplers, images, g, **consts):
        """Run a pass that writes the smoke grid images[0]: on the active blocks, or on the groups g when there is no block list.
        Blocks written before that are not active any more are cleared, so everything outside the list is 0"""
        dst = self.tex[images[0][1]]
        if self.act is None:
            gpu.compute.dispatch(self._run(name, samplers=samplers, images=images, **consts), *g)
            self.wrote.pop(id(dst), None)
            return
        old = self.wrote.get(id(dst))
        old = old[1] if old is not None and old[0] is dst else np.ones_like(self.act)      # (written cell by cell: anything may be in it)
        stale = old & ~self.act
        if stale.any():
            tex, rows = self._block_list(stale)
            gpu.compute.dispatch(self._run("clear4", images=images[:1], blocks=tex, N=self.Nf), BLOCK_ROW, rows, 1)
        self.wrote[id(dst)] = (dst, self.act)
        tex, rows = self.act_tex
        gpu.compute.dispatch(self._run(name, samplers=samplers, images=images, blocks=tex, **consts), BLOCK_ROW, rows, 1)

    def _run(self, name, samplers=(), images=(), blocks=None, **consts):
        sh = shader_for(name, tuple(self.tex[tex].format for _nm, tex in images), blocks is not None)
        if blocks is not None:
            sh.uniform_sampler("blk", blocks)
        for nm, tex in samplers:
            sh.uniform_sampler(nm, self.tex[tex])
        for nm, tex in images:
            sh.image(nm, self.tex[tex])
        for nm, val in consts.items():
            if isinstance(val, int) or (isinstance(val, tuple) and isinstance(val[0], int)):
                sh.uniform_int(nm, val)
            else:
                sh.uniform_float(nm, val)
        return sh

    def _upload_points(self, names=None, local=None, owner=None, key="pts"):
        """Surface points of the emitters (or colliders), world -> domain voxel coords, as an RGBA32F 2D texture.
        Re-done every step, so moving objects are followed"""
        if names is None:
            names, local, owner = self.emitter_names, self.points_local, self.points_owner
        domain = bpy.data.objects[self.domain_name]
        mods = _emit_mods(names, bpy.context.scene.frame_current) if key == "pts" else None   # each emitter's own settings
        # nothing moved or deformed since the last upload (most substeps): keep the texture
        ck = (tuple(map(tuple, domain.matrix_world)), bpy.context.scene.frame_current,
              tuple((tuple(map(tuple, o.matrix_world)), _GEOM_STAMP.get(n, 0)) if (o := bpy.data.objects.get(n)) else None for n in names),
              None if mods is None else mods.tobytes())
        cache = self._uploads
        if key in self.tex and cache.get(key, (None,))[0] == ck:
            return cache[key][1]
        if key == "pts":
            self.surf.refresh(names, local)                  # deforming emitters: follow their shape
        elif key == "cpts" and self.csurf is not None:
            self.csurf.refresh(names, local)
        to_dom = domain.matrix_world.inverted()
        out, owners = [], []
        attr = key == "pts" and (self.surf.any_attr or mods is not None)
        if attr:                                             # volume points (after the surface ones) carry no attributes
            nv = len(local) - len(self.surf.owner)
            pat = np.concatenate([self.surf.pat, np.ones((nv, 4), np.float32)])
            pvel = np.concatenate([self.surf.pvel, np.zeros((nv, 4), np.float32)])
            pcol = np.concatenate([self.surf.pcol, np.zeros((nv, 4), np.float32)])
            ppv = np.concatenate([self.surf.ppv, np.zeros((nv, 4), np.float32)])
            plife = np.concatenate([self.surf.plife, np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (nv, 1))])
            vs = np.array(self.voxel_size() * max(domain.matrix_world.to_scale()), np.float32)   # metres per voxel
            dq = domain.matrix_world.to_quaternion().inverted()
            a_out, v_out, c_out, pv_out, pl_out = [], [], [], [], []
        for i, name in enumerate(names):
            o = bpy.data.objects.get(name)
            if o is None:
                continue
            m = np.array(to_dom @ o.matrix_world, dtype=np.float32)
            sel = owner == i
            p = local[sel]
            p = p @ m[:3, :3].T + m[:3, 3]
            if mods is not None and not mods[i].any():   # off (all 0, or outside its frames): its points go outside the box
                p = np.tile(np.array(self.bmin - self.bsize, np.float32), (len(p), 1))
            out.append(p)
            owners.append(np.full(len(p), i))
            if attr:
                r = np.array((dq @ o.matrix_world.to_quaternion()).to_matrix(), np.float32)   # the object's axes -> the box's
                pv = pvel[sel].copy()
                pv[:, :3] = (pv[:, :3] @ r.T) / vs                                          # m/s -> voxels/s
                a_out.append(pat[sel] * mods[i] if mods is not None else pat[sel])   # Geometry Nodes x the panel
                v_out.append(pv)
                c_out.append(pcol[sel])
                qv = ppv[sel].copy()
                qv[:, :3] = (qv[:, :3] @ r.T) / vs
                pv_out.append(qv)
                pl_out.append(plife[sel])
        pts = np.concatenate(out) if out else np.zeros((1, 3), np.float32)
        if key == "pts":
            self.points_owner_live = np.concatenate(owners) if owners else np.zeros(1, int)   # emitter of each uploaded point
            self.attr_live = (tuple(np.concatenate(x) for x in (a_out, v_out, c_out, pv_out, pl_out))
                              if attr and a_out else None)
        vox = (pts - np.array(self.bmin, np.float32)) / np.array(self.bsize, np.float32) * np.array(self.Nf, np.float32)
        if key == "pts":
            self.pts_vox = vox
        elif key == "cpts":
            self.cpts_vox = vox
        w = 256
        h = (len(vox) + w - 1) // w
        buf = np.zeros((h * w, 4), np.float32)
        buf[: len(vox), :3] = vox
        self.tex[key] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, buf.ravel()))
        if key == "pts" and self.attr_live is not None:
            for k2, arr in (("attr_pat", self.attr_live[0]), ("attr_vel", self.attr_live[1])):
                b2 = np.zeros((h * w, 4), np.float32)
                b2[: len(arr)] = arr
                self.tex[k2] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, b2.ravel()))
        cache[key] = (ck, (len(vox), w))
        return len(vox), w

    def _ext_forces(self, s, dt):
        """Force objects of the scene (Line Force, Eddies, Vector Field) -> one pass: vel -> vel2. False: none"""
        objs = [o for o in bpy.context.scene.objects if o.type == "EMPTY" and o.sloppy_fire_force.kind != "NONE" and o.visible_get()]
        bfields = [o for o in _field_objects(bpy.context.scene) if o.visible_get()][:8]
        if not objs and not bfields:
            return False
        domain = bpy.data.objects[self.domain_name]
        vs = self.voxel_size() * max(domain.matrix_world.to_scale())            # metres per voxel
        vox = 1.0 / min(vs)
        to_vox = (Matrix.Diagonal((*(self.Nf[i] / self.bsize[i] for i in range(3)), 1.0)) @ Matrix.Translation(-self.bmin)
                  @ domain.matrix_world.inverted())                             # world -> voxels
        d = np.zeros(16 * 2 + 4 + 8 * 3 * 4 + 16 * 2 * 4 + 4 + 8 * 4 * 4 + 4 * 3 * 4 + 4, np.float32)
        o_la, o_lb, o_lf, o_ec, o_ea = 36, 36 + 32, 36 + 64, 36 + 96, 36 + 96 + 64
        o_cnt = o_ea + 64
        nl = ne = nr = 0
        rings = []
        field = None
        for o in objs:
            f = o.sloppy_fire_force
            m = o.matrix_world
            if f.kind == "LINE" and nl < 8:
                half = m.to_3x3() @ Vector((0.0, 0.0, o.empty_display_size))
                a, b = to_vox @ (m.translation - half), to_vox @ (m.translation + half)
                d[o_la + nl * 4:o_la + nl * 4 + 4] = (*a, f.radius * vox)
                d[o_lb + nl * 4:o_lb + nl * 4 + 4] = (*b, f.strength * vox)
                d[o_lf + nl * 4] = f.flow * vox
                nl += 1
            elif f.kind == "RING" and len(rings) < 4:
                rings.append((o, f))
            elif f.kind == "EDDIES":
                for e in self._eddies(o, f, dt):
                    if ne >= 16:
                        break
                    c, axis, r, strength = e
                    d[o_ec + ne * 4:o_ec + ne * 4 + 4] = (*(to_vox @ c), r * vox)
                    va = (to_vox.to_3x3() @ axis).normalized()          # world -> voxel axes (a turned or squashed box)
                    d[o_ea + ne * 4:o_ea + ne * 4 + 4] = (*va, strength * vox)
                    ne += 1
            elif f.kind == "FIELD" and field is None:
                tex = _field_texture(f)
                if tex is not None:
                    field = tex
                    # voxel -> world -> the empty's cube (-size..size) -> [0,1]
                    sz = o.empty_display_size
                    to_uvw = Matrix.Translation((0.5, 0.5, 0.5)) @ Matrix.Diagonal((0.5 / sz, 0.5 / sz, 0.5 / sz, 1.0)) @ m.inverted()
                    vf = to_uvw @ to_vox.inverted()
                    vfm = (to_vox.to_3x3() @ m.to_3x3().normalized()).to_4x4()   # field vectors (m/s, in the box's axes) -> voxels/s
                    d[0:16] = [vf[r][c] for c in range(4) for r in range(4)]
                    d[16:32] = [vfm[r][c] for c in range(4) for r in range(4)]
                    d[32:36] = (1.0, f.steer, f.push, f.strength)
        o_bp = o_cnt + 4
        o_bx, o_bf, o_bs = o_bp + 32, o_bp + 64, o_bp + 96
        for i, o in enumerate(bfields):
            fd, m = o.field, o.matrix_world
            kind = BLENDER_FIELDS[fd.type]
            ax = (to_vox.to_3x3() @ (m.to_3x3() @ Vector((0.0, 0.0, 1.0)))).normalized()
            strength = fd.linear_drag if kind == 5 else fd.strength * vox
            d[o_bp + i * 4:o_bp + i * 4 + 4] = (*(to_vox @ m.translation), kind)
            d[o_bx + i * 4:o_bx + i * 4 + 4] = (*ax, strength)
            d[o_bf + i * 4:o_bf + i * 4 + 4] = (fd.falloff_power, fd.distance_max * vox if fd.use_max_distance else 0.0,
                                                fd.distance_min * vox if fd.use_min_distance else 0.0, fd.flow if kind != 5 else 0.0)
            shape = 2.0 if fd.falloff_type == "TUBE" else 1.0 if fd.shape == "PLANE" else 0.0
            d[o_bs + i * 4:o_bs + i * 4 + 4] = (shape, max(fd.size, 1e-3) * vox, ((fd.seed + self.seed) % 97) * 7.31, fd.quadratic_drag / vox if kind == 5 else 0.0)
        o_rc = o_bs + 32
        o_rn, o_rf, o_rcnt = o_rc + 16, o_rc + 32, o_rc + 48
        for o, f in rings:                                  # the ring is the empty's circle (radius = its Size x scale), in its XY plane
            m = o.matrix_world
            n = (to_vox.to_3x3() @ (m.to_3x3() @ Vector((0.0, 0.0, 1.0)))).normalized()
            rad = o.empty_display_size * max(m.to_scale()[0], m.to_scale()[1])
            d[o_rc + nr * 4:o_rc + nr * 4 + 4] = (*(to_vox @ m.translation), rad * vox)
            d[o_rn + nr * 4:o_rn + nr * 4 + 4] = (*n, f.radius * vox)
            d[o_rf + nr * 4:o_rf + nr * 4 + 2] = (f.strength * vox, f.flow * vox)
            nr += 1
        d[o_rcnt] = nr
        d[o_cnt:o_cnt + 4] = (nl, ne, len(bfields), vox)
        if not (nl or ne or nr or bfields or field is not None):
            return False
        ubo = _UBOS.get(("forces", self.domain_name))
        if ubo is None:
            ubo = _UBOS[("forces", self.domain_name)] = gpu.types.GPUUniformBuf(d)
        else:
            ubo.update(d)
        sh = self._run("extforce", samplers=[("vel", "vel")], images=[("dst", "vel2")], N=self.Ncf, dt=dt, hc=float(self.h))
        sh.uniform_sampler("field", field if field is not None else _dummy3d())
        sh.uniform_block("F", ubo)
        gpu.compute.dispatch(sh, *self._flow_groups(self._groups()))
        return True

    def _eddies(self, o, f, dt):
        """The eddies of one Eddies object: they appear, drift and fade inside its box. -> [(centre, axis, radius, strength)]"""
        st = self.eddy_state.setdefault(o.name, [])
        if self.eddy_rng is None:
            self.eddy_rng = np.random.default_rng(7 + self.seed * 101)
        rng = self.eddy_rng
        m, sz = o.matrix_world, o.empty_display_size
        for e in st:
            e["age"] += dt
            e["pos"] += e["drift"] * dt
        st[:] = [e for e in st if e["age"] < e["life"]][: f.count]
        while len(st) < f.count:
            ax = Vector(rng.normal(size=3)).normalized()
            st.append(dict(pos=Vector(rng.uniform(-1.0, 1.0, 3)), drift=Vector(rng.normal(size=3)) * 0.15, axis=ax,
                           age=0.0 if st else float(rng.uniform(0.0, f.life)), life=f.life * float(rng.uniform(0.6, 1.4))))
        out = []
        for e in st:
            fade = math.sin(math.pi * min(e["age"] / e["life"], 1.0))
            out.append((m @ (e["pos"] * sz), (m.to_3x3() @ e["axis"]).normalized(), f.radius, f.strength * fade))
        return out

    def _filters(self, s):
        """Volume filters -> the texture the viewport and the bake show (self.view): 'scal' when none is on"""
        key = (self.frame, _filter_key(s))
        if key != self.filter_key:
            self.light_key = None                           # the light pass reads the filtered volume
        self.filter_key = key
        on = (s.live_filter_sharpen != 0.0 or s.live_filter_dilate != 0 or s.live_filter_modulation > 0.0 or s.live_slice != "NONE"
              or s.live_filter_motion_blur > 0.0)
        if not on:
            self.view = "scal"
            for k in ("fscal", "fscal2"):
                self.tex.pop(k, None)
            return
        for k in ("fscal", "fscal2"):
            if k not in self.tex:
                t = _new_tex(self.N, format="RGBA32F")
                t.filter_mode(True)
                self.tex[k] = t
        D, g = gpu.compute.dispatch, self._groups()
        axis = {"NONE": 0.0, "X": 1.0, "Y": 2.0, "Z": 3.0}[s.live_slice]
        self._smoke_pass("vfilter", [("src", "scal")], [("dst", "fscal")], g, N=self.Nf,
                    fp=(s.live_filter_sharpen, s.live_filter_modulation, axis, s.live_slice_soft),
                    sl=(s.live_slice_from, s.live_slice_to, 0.0, 0.0), shm=FILTER_FIELDS[s.live_filter_sharpen_what])
        a, b = "fscal", "fscal2"
        for _ in range(abs(s.live_filter_dilate)):
            self._smoke_pass("vdilate", [("src", a)], [("dst", b)], g, N=self.Nf, grow=float(s.live_filter_dilate),
                             dm=FILTER_FIELDS[s.live_filter_dilate_what])
            a, b = b, a
        if s.live_filter_motion_blur > 0.0:                # shutter: the part of a frame (1/24 s of simulated time) the blur spans
            D(self._run("vblur", samplers=[("src", a), ("vel", "vel")], images=[("dst", b)], N=self.Nf,
                        mb=(s.live_filter_motion_blur / 24.0 * s.live_speed, 4.0, 0.0, 0.0)), *g)
            self.wrote.pop(id(self.tex[b]), None)
            a, b = b, a
        self.view = a

    def _dyes(self):
        """Per emitter: (r, g, b, 2) when it has its own smoke colour, (0, 0, 0, 1) for plain smoke. None: nobody is coloured"""
        out, any_dye = [], False
        for name in self.emitter_names:
            o = bpy.data.objects.get(name)
            if o is not None and o.sloppy_fire_dye:
                out.append((*o.sloppy_fire_dye_color, 2.0))
                any_dye = True
            else:
                out.append((0.0, 0.0, 0.0, 1.0))
        return out if any_dye else None

    def _dye_step(self, dt, on):
        dyes = self._dyes()
        pc = self.attr_live[2] if self.attr_live is not None and self.attr_live[2][:, 3].any() else None   # tf_color of the points
        if dyes is None and pc is not None:
            dyes = [(0.0, 0.0, 0.0, 1.0)] * len(self.emitter_names)
        if dyes is None:
            for k in ("dye", "dye2", "emc", "pcol"):
                self.tex.pop(k, None)
            return
        N, g = self.Nf, self._groups()
        for k in ("dye", "dye2", "emc"):
            if k not in self.tex:
                t = gpu.types.GPUTexture(self.N, format="RGBA32F")
                t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
                t.filter_mode(True)
                self.tex[k] = t
        self.tex["emc"].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
        w = self.wpts
        h = (self.npts + w - 1) // w
        buf = np.zeros((h * w, 4), np.float32)
        cols = np.array(dyes, np.float32)
        own = self.points_owner_live
        buf[: len(own)] = cols[own]
        if pc is not None:
            has = pc[:, 3] > 0.0
            buf[: len(pc)][has] = np.concatenate([pc[has, :3], np.full((int(has.sum()), 1), 2.0, np.float32)], 1)
        self.tex["pcol"] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, buf.ravel()))
        D = gpu.compute.dispatch
        D(self._run("dye_splat", samplers=[("pts", "pts"), ("pcol", "pcol")], images=[("dst", "emc")], N=N, count=self.npts, width=w),
          (self.npts + 63) // 64, 1, 1)
        D(self._run("advect_dye", samplers=[("vel", "vel"), ("dye", "dye"), ("emc", "emc"), ("solid", "solid")], images=[("dst", "dye2")],
                    N=N, dt=dt, on=on), *g)
        self.tex["dye"], self.tex["dye2"] = self.tex["dye2"], self.tex["dye"]

    def _emitters_center(self):
        objs = [bpy.data.objects[n] for n in self.emitter_names if n in bpy.data.objects]
        if not objs:
            return None
        return sum((o.matrix_world.translation for o in objs), Vector()) / len(objs)

    def _follow(self, s):
        """Follow Domain: move the box with its emitters, in whole voxels, and move the contents back the other way"""
        domain = bpy.data.objects[self.domain_name]
        fo = s.live_follow_object
        c = fo.matrix_world.translation.copy() if fo is not None else self._emitters_center()
        if c is None:
            return
        if (fo.name if fo else None) != self.follow_target:     # other target: start over from here
            self.follow_target = fo.name if fo else None
            self.follow_offset = None
        if not s.live_follow or self.follow_offset is None:
            self.follow_offset = domain.matrix_world.translation - c
            return
        want = c + self.follow_offset - domain.matrix_world.translation          # world
        q = domain.matrix_world.to_3x3().inverted() @ want                       # domain local
        vs = self.voxel_size()
        d = [int(round(q[i] / vs[i] / self.h)) * self.h for i in range(3)]   # (Fine Smoke: whole flow cells)
        if not any(d):
            return
        D = gpu.compute.dispatch
        g = self._groups()
        tmp = {}
        for k in ("vel", "scal", "dye"):
            if k not in self.tex:
                continue
            other = {"vel": "vel2", "scal": "scal2", "dye": "dye2"}[k]
            if k == "vel":
                D(self._run("shift", samplers=[("src", k)], images=[("dst", other)], N=self.Ncf,
                            d=(d[0] // self.h, d[1] // self.h, d[2] // self.h, 0)), *self._flow_groups(g))
            else:
                D(self._run("shift", samplers=[("src", k)], images=[("dst", other)], N=self.Nf, d=(d[0], d[1], d[2], 0)), *g)
            tmp[k] = other
        for k, other in tmp.items():
            self.tex[k], self.tex[other] = self.tex[other], self.tex[k]
        for k in ("p", "p2"):
            self.tex[k].clear(format="FLOAT", value=(0.0,))
        for slot in range(4):
            pp = _pkeys(slot)[0]
            if pp in self.tex:
                D(self._run("pshift", images=[("ppos", pp)], d=(float(d[0]), float(d[1]), float(d[2]), 0.0), count=PCOUNT), PCOUNT // 64, 1, 1)
        move = domain.matrix_world.to_3x3() @ Vector(d[i] * vs[i] for i in range(3))
        domain.matrix_world = Matrix.Translation(move) @ domain.matrix_world
        self.shift = [self.shift[i] + d[i] for i in range(3)]
        self.light_key = None

    def step(self, s, dt):
        """One step of the simulation: emitters and solids, the flow, the pressure, masks, coloured smoke, particles"""
        dom = bpy.data.objects.get(self.domain_name)
        if dom is not None:
            s = fire_settings(dom)                         # always the fire's own settings, whoever steps it
        self._follow(s)
        if self.emit_key != (s.live_emit_from, bool(s.live_solid_emitter)):
            self._emit_points(s)
        if self.half != bool(s.live_half_precision):        # Half Precision switched: the in-between grids in the other format
            self.half = bool(s.live_half_precision)
            for k in HALF_GRIDS:
                t = gpu.types.GPUTexture(self._size(k), format="RGBA16F" if self.half else "RGBA32F")
                t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
                t.filter_mode(True)
                self.tex[k] = t
            self.light_key = None                           # (the lighting is made again)
        count, width = self._upload_points()
        self.npts, self.wpts = count, width
        self._read_occ(s)
        g = self._active_groups(s)
        gc = self._flow_groups(g)
        attr, mk, emv, solid_emit, solid, moving = self._step_emitters(s, g, count, width, dt)
        if solid and self.h > 1:
            gpu.compute.dispatch(self._run("flow_solid", samplers=[("sol", "solid")], images=[("dst", "solidc")], N=self.Ncf), *gc)
            if moving:
                self._grid("solidvc", self.Nc)
                gpu.compute.dispatch(self._run("flow_vel", samplers=[("src", "solidv")], images=[("dst", "solidvc")], N=self.Ncf), *gc)
        self._plan_blocks(s, dt, g)
        on, vs = self._step_flow(s, dt, g, gc, attr, mk, emv, solid_emit)
        self._step_pressure(s, gc, solid, moving)
        self._step_masks(g)
        self._dye_step(dt, 1.0 if on > 0.0 else 0.0)
        self._step_particles(s, dt, on, vs)
        self.frame += 1
        self.time += dt
        self._filters(s)                                   # after the frame count: the draw sees an up-to-date key

    def _grid(self, k, size, fmt="RGBA32F"):
        """Texture k (made the first time, cleared)"""
        if k not in self.tex:
            t = self.tex[k] = gpu.types.GPUTexture(size, format=fmt)
            t.filter_mode(True)
        self.tex[k].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if fmt.startswith("RGBA") else (0.0,))
        return k

    def _collider_motion(self, s, dt):
        """Moving colliders push the gas. When the colliders moved (a new frame, or dragged), their points glide from where they
        were to the new place over the substeps of a frame, with the velocity of that move.
        -> True when this step's points ('cpts_m') carry velocities ('cvel'); False: at rest, the points in 'cpts'"""
        vox = self.cpts_vox
        st = self.cmove
        frame = bpy.context.scene.frame_current
        n = max(1, s.live_substeps)
        if st is None or st["src"] is not vox:            # a new upload: something moved
            prev = st["pos"] if st is not None else None   # (from where the points are now, also halfway through a move)
            jump = st is None or frame - st["frame"] not in (0, 1)   # scrubbing, a jump of frames: no velocity, just go there
            if prev is None or jump or len(prev) != len(vox) or not np.any(vox != prev):
                self.cmove = dict(src=vox, pos=vox, frame=frame, k=n, start=vox, vel=None)
                return False
            st = self.cmove = dict(src=vox, pos=prev, frame=frame, k=0, start=prev, vel=(vox - prev) / (n * dt))
        if st["vel"] is None or st["k"] >= n:
            st["pos"] = vox
            return False
        st["k"] += 1
        st["pos"] = st["start"] + (vox - st["start"]) * (st["k"] / n)
        w = self._uploads["cpts"][1][1]
        h = (len(vox) + w - 1) // w
        for key, arr in (("cpts_m", st["pos"]), ("cvel", st["vel"])):
            buf = np.zeros((h * w, 4), np.float32)
            buf[: len(arr), :3] = arr
            self.tex[key] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, buf.ravel()))
        return True

    def _step_emitters(self, s, g, count, width, dt):
        """The emitter mask (with attributes: mask4 and the emitters' velocities) and the solid cells (colliders, walls, solid emitters).
        -> (emitters carry attributes, mask texture, emitter velocity texture, solid emitters, anything solid in the box)"""
        N, D = self.Nf, gpu.compute.dispatch
        attr = self.attr_live is not None
        if attr:                                             # the emitters carry attributes (Geometry Nodes): fuel, smoke, heat, velocity
            for k in ("mask4", "emv"):
                if k not in self.tex:
                    t = gpu.types.GPUTexture(self.N, format="RGBA32F")
                    t.filter_mode(True)
                    self.tex[k] = t
                self.tex[k].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
            D(self._run("splat_attr", samplers=[("pts", "pts"), ("pat", "attr_pat"), ("pvel", "attr_vel")], images=[("dst", "mask4"), ("dstv", "emv")],
                        N=N, count=count, width=width, fp=FINE_FP if self.h > 1 else 2), (count + 63) // 64, 1, 1)
        else:
            for k in ("mask4", "emv", "attr_pat", "attr_vel"):
                self.tex.pop(k, None)
            if self.mask_from is not self.tex["pts"]:       # (emitters at rest: the mask is still right)
                D(self._run("clear", images=[("dst", "mask")], N=N), *self._groups())
                D(self._run("splat", samplers=[("pts", "pts")], images=[("dst", "mask")], N=N, count=count, width=width, fp=FINE_FP if self.h > 1 else 2),
                  (count + 63) // 64, 1, 1)
        self.mask_from = None if attr or self.solid_emit else self.tex["pts"]
        mk = "mask4" if attr else "mask"
        if self.solid_used:
            D(self._run("clear", images=[("dst", "solid")], N=N), *self._groups())
        moving = False
        if self.collider_names:
            count, width = self._upload_points(self.collider_names, self.cpoints_local, self.cpoints_owner, "cpts")
            moving = self._collider_motion(s, dt)
            if moving:                                       # their cells get their velocity
                self._grid("solidv", self.N)
                D(self._run("splat_solid", samplers=[("pts", "cpts_m"), ("pvel", "cvel")], images=[("dst", "solid"), ("dstv", "solidv")],
                            N=N, count=count, width=width), (count + 63) // 64, 1, 1)
            else:
                D(self._run("splat", samplers=[("pts", "cpts")], images=[("dst", "solid")], N=N, count=count, width=width, fp=2),
                  (count + 63) // 64, 1, 1)
        walls = (1.0 if s.live_closed_sides else 0.0, 1.0 if s.live_closed_top else 0.0, 0.0, 0.0)
        if walls[0] or walls[1]:
            D(self._run("walls", images=[("dst", "solid")], N=N, w=walls), *g)
        solid_emit = self.solid_emit
        self.solid_used = bool(self.collider_names or solid_emit or walls[0] or walls[1])
        if solid_emit:                                       # the emitters' inside is solid; fuel from the cells just outside
            if "inner" not in self.tex:
                self.tex["inner"] = _new_tex(self.N, format="R32F")
            D(self._run("clear", images=[("dst", "inner")], N=N), *g)
            count, width = self._upload_points(self.emitter_names, self.spoints_local, self.spoints_owner, "spts")
            for k in ("inner", "solid"):
                D(self._run("splat", samplers=[("pts", "spts")], images=[("dst", k)], N=N, count=count, width=width, fp=2),
                  (count + 63) // 64, 1, 1)
            self._solid_blocks(g, ("inner", "solid"))
            if attr:                                         # (Geometry Nodes values and velocities go to that layer too)
                for k in ("mask4s", "emvs"):
                    if k not in self.tex:
                        self.tex[k] = _new_tex(self.N, format="RGBA32F")
                D(self._run("shell4", samplers=[("solid", "solid"), ("inner", "inner"), ("src", "mask4"), ("srcv", "emv")],
                            images=[("dst", "mask4s"), ("dstv", "emvs")], N=N, wd=self.h), *g)
                mk = "mask4s"
            else:
                D(self._run("shell", samplers=[("solid", "solid"), ("inner", "inner")], images=[("dst", "mask")], N=N, wd=self.h), *g)
        elif self.collider_names or walls[0] or walls[1]:
            self._solid_blocks(g, ("solid",))
        emv = "emvs" if solid_emit and attr else "emv"
        return attr, mk, emv, solid_emit, bool(self.collider_names or solid_emit or walls[0] or walls[1]), moving

    def _solid_blocks(self, g, keys):
        """Fine Smoke: these solid grids in whole flow cells"""
        if self.h == 1:
            return
        if "solidb" not in self.tex:
            t = self.tex["solidb"] = gpu.types.GPUTexture(self.N, format="R32F")
            t.clear(format="FLOAT", value=(0.0,))
            t.filter_mode(True)
        for k in keys:
            gpu.compute.dispatch(self._run("solid_blocks", samplers=[("sol", k)], images=[("dst", "solidb")], N=self.Nf), *g)
            self.tex[k], self.tex["solidb"] = self.tex["solidb"], self.tex[k]

    def _step_flow(self, s, dt, g, gc, attr, mk, emv, solid_emit):
        """Move the velocity and the gas with the flow, emit and burn, then the forces. -> (emission now 0..1, metres per voxel)"""
        N, D = self.Nf, gpu.compute.dispatch
        nref = self.nref(s)
        scale = nref / 64.0  # forces are tuned at 64 voxels; keep the look when the resolution (or, with Lock Fire Size, the box) changes
        vs = self.voxel_size() * max(bpy.data.objects[self.domain_name].matrix_world.to_scale())   # metres per voxel
        amb = tuple(s.live_wind[i] / vs[i] for i in range(3))
        jw = _jet(s, self.emitter_names)
        jw = bpy.data.objects[self.domain_name].matrix_world.to_quaternion().inverted() @ jw   # into the box's axes
        jet = tuple(jw[i] / vs[i] for i in range(3))
        fd = s.live_flow_detail
        h, Nc = self.h, self.Ncf                            # the flow grid (Fine Smoke: cells of h voxels; velocity in voxels/s)
        if fd > 0.0:
            D(self._run("advect_vel_sl", samplers=[("vel", "vel")], images=[("dst", "velh")], N=Nc, dt=dt / h), *gc)
        D(self._run("advect_vel", samplers=[("vel", "vel"), ("hat", "velh")], images=[("dst", "vel2")], N=Nc, dt=dt / h,
                    damp=0.998 * math.exp(-s.live_drag * dt), amb=amb, sharp=fd, h=float(h)), *gc)
        on = _emit_on(s, self.time)                         # bursts: emit only now and then (and some bursts stronger)
        self._smoke_pass("advect_sl", [("vel", "vel2"), ("scal", "scal")], [("dst", "hat")], g, N=N, dt=dt)
        trail = "trail" in self.tex and any(_trails(ps) for _k, ps in particle_systems(s))
        trl = (1.0 if trail else 0.0, 0.0, 0.0, 0.0)
        self.tex["occ"].clear(format="FLOAT", value=(0.0,))
        self.occ_ok = True
        self._smoke_pass("advect_scal", [("vel", "vel2"), ("scal", "scal"), ("mask", mk), ("hat", "hat"), ("solid", "solid"),
                                         ("trail", "trail" if trail else "mask")],
                    [("dst", "scal2"), ("occ", "occ")], g, N=N, dt=dt, sharp=s.live_sharpness, trl=trl, revert=1.0 if s.live_limiter == "REVERT" else 0.0,
                    diss=s.live_dissipation, fl_life=max(s.live_flame_life, 0.01), attr=1.0 if attr else 0.0,
                    enoise=(s.live_emit_noise, s.live_emit_noise_size * nref / max(N), s.live_emit_noise_speed, _seed_offset(self.seed)),
                    emit=(s.live_fuel * on, on, 0.08 * s.live_smoke_amount * on, self.time),
                    burn=(s.live_burn_rate, 0.6, 0.25 * s.live_smoke_amount, s.live_cooling))
        # Vorticity Size: the eddies keep their size in the box (in flow cells). The swirl of a flow cell is measured per cell, h voxels:
        # / h gives it per voxel, as the velocity
        st = float(max(1, round(s.live_vorticity_size * nref / 64.0 / h)))
        D(self._run("curl", samplers=[("vel", "vel2")], images=[("dst", "crl")], N=Nc, st=st), *gc)
        smoke_sw = s.live_smoke_vorticity > 0.0           # Smoke Swirl: a second curl at its own size, used only in cooled smoke
        st2 = float(max(1, round(s.live_smoke_vorticity_size * nref / 64.0 / h)))
        if smoke_sw and st2 != st:
            D(self._run("curl", samplers=[("vel", "vel2")], images=[("dst", "crl2")], N=Nc, st=st2), *gc)
        c2 = "crl2" if smoke_sw and st2 != st else "crl"
        D(self._run("forces", samplers=[("vel", "vel2"), ("scal", "scal2"), ("crl", "crl"), ("crl2", c2), ("mask", mk), ("emv", emv if attr else "mask")],
                    images=[("dst", "vel")],
                    N=Nc, dt=dt, frc=(s.live_buoyancy * scale, s.live_smoke_weight * scale, s.live_vorticity * scale / h, s.live_flame_vorticity * scale / h),
                    wind=(*amb, 0.5), turb=(s.live_turbulence * scale * 4.0, s.live_turbulence_size * nref / 64.0 / h, self.time, _seed_offset(self.seed)),
                    jet=(*jet, 1.0 if any(s.live_jet) else 0.0), attr=1.0 if attr else 0.0, push=0.0 if solid_emit else 0.6, st=st,
                    shred=(s.live_shredding * scale * 4.0, s.live_shred_heat, s.live_shred_width, s.live_shred_size * nref / 64.0 / h),
                    smk=(s.live_smoke_vorticity * scale / h if smoke_sw else 0.0, st2, 0.0, 0.0),
                    h=float(h)), *gc)
        if self._ext_forces(s, dt):
            self.tex["vel"], self.tex["vel2"] = self.tex["vel2"], self.tex["vel"]
        return on, vs

    def _step_pressure(self, s, g, solid, moving=False):
        """Make the flow free of divergence (Jacobi iterations, starting from the last pressure), then the new fields become current"""
        N, D = self.Ncf, gpu.compute.dispatch                 # (all on the flow grid)
        fs = self.fsolid
        # a rate per second: the same at any resolution (as at 128 before). The divergence of a flow cell is per cell (h voxels): x h
        sv = ("solidvc" if self.h > 1 else "solidv") if moving else fs      # the colliders' velocity (moving), else not read
        D(self._run("divergence", samplers=[("vel", "vel"), ("scal", "scal2"), ("sol", fs), ("solv", sv)], images=[("dst", "div")], N=N,
                    expansion=s.live_expansion * 2.0 * self.h * (FINE_EXPANSION if self.h > 1 else 1.0), h=float(self.h), mv=1.0 if moving else 0.0), *g)
        a, b = "p", "p2"
        if s.live_expansion > 0.0:                          # keep part of the last pressure: all of it bounces back after a blast
            D(self._run("pscale", images=[("prs", "p")], N=N, k=0.7), *g)
        if s.live_pressure_solver == "MULTIGRID":
            a = self._mg_solve(g, solid, s.live_pressure_cycles)
        elif solid:
            D(self._run("nbrmask", samplers=[("solid", fs)], images=[("dst", "nbr")], N=N), *g)
            for _ in range(s.live_pressure_iterations):
                D(self._run("jacobi", samplers=[("prs", a), ("div", "div"), ("nbr", "nbr")], images=[("dst", b)], N=N), *g)
                a, b = b, a
        else:                                               # nothing solid in the box: half the texture reads
            for _ in range(s.live_pressure_iterations):
                D(self._run("jacobi_open", samplers=[("prs", a), ("div", "div")], images=[("dst", b)], N=N), *g)
                a, b = b, a
        D(self._run("project", samplers=[("vel", "vel"), ("prs", a), ("solid", fs), ("solv", sv)], images=[("dst", "vel2")], N=N,
                    mv=1.0 if moving else 0.0), *g)
        if a != "p":                                        # the next step starts from this pressure
            self.tex["p"], self.tex["p2"] = self.tex["p2"], self.tex["p"]
        self.tex["vel"], self.tex["vel2"] = self.tex["vel2"], self.tex["vel"]
        self.tex["scal"], self.tex["scal2"] = self.tex["scal2"], self.tex["scal"]

    def _mg_solve(self, g, solid, cycles):
        """Multigrid pressure: V-cycles over the grid and coarser copies of it (each half the size). Smoothing on a level removes
        the errors of its own size, so the large ones, which Jacobi needs hundreds of iterations for, go on the small grids.
        -> the texture with the result ("p" or "p2")"""
        D = gpu.compute.dispatch
        n0 = (self.Nc[0], self.Nc[1], g[2] * GROUP)           # Adaptive Height: only the active layers (above: pressure 0)
        sizes = [n0]
        while min(sizes[-1]) >= 8 and len(sizes) < MG["levels"]:
            sizes.append(tuple((v + 1) // 2 for v in sizes[-1]))
        L = len(sizes)
        full = [self.Nc]
        for _l in range(1, L):
            full.append(tuple((v + 1) // 2 for v in full[-1]))
        for lv in range(1, L):                                # the coarse levels' textures (made once, the size of the whole box)
            for k in ("mgp", "mgq", "mgb", "mgs"):
                key = f"{k}{lv}"
                if key not in self.tex:
                    t = gpu.types.GPUTexture(full[lv], format="R32F")
                    t.filter_mode(True)
                    t.clear(format="FLOAT", value=(0.0,))
                    self.tex[key] = t
        grp = lambda n: ((n[0] + GROUP - 1) // GROUP, (n[1] + GROUP - 1) // GROUP, (n[2] + GROUP - 1) // GROUP)  # noqa: E731
        fl = lambda n: tuple(float(v) for v in n)                # noqa: E731
        hs = 1.0 if solid else 0.0
        names = [["p", "p2"]] + [[f"mgp{lv}", f"mgq{lv}"] for lv in range(1, L)]
        rhs = ["div"] + [f"mgb{lv}" for lv in range(1, L)]
        sol = [self.fsolid] + [f"mgs{lv}" for lv in range(1, L)]
        if solid:
            for lv in range(1, L):
                D(self._run("mg_solid", samplers=[("sol", sol[lv - 1])], images=[("dst", sol[lv])], N=fl(sizes[lv - 1]), NC=fl(sizes[lv])),
                  *grp(sizes[lv]))

        def gd(lv):                                           # the outside value (x the cell's own): 0 half a fine voxel past the box
            return 1.0 - 1.0 / (0.5 + 0.5 / 2 ** lv)

        def gdh(lv):                                          # the same on the high sides: the true distance from the last cell's centre
            # to that wall, in this level's cells (an odd size on the way down leaves the box's end inside the last coarse cell;
            # on the coarsest levels even before its centre: then the wall is taken a quarter cell past it)
            return tuple(1.0 - 1.0 / max((n0[a] + 0.5) / 2 ** lv - (sizes[lv][a] - 0.5), 0.25) for a in range(3))

        def smooth(lv, count):
            a, b = names[lv]
            for _ in range(count):
                D(self._run("mg_smooth", samplers=[("prs", a), ("rhs", rhs[lv]), ("sol", sol[lv])], images=[("dst", b)],
                            N=fl(sizes[lv]), h2=float(4 ** lv), hs=hs, w=MG["omega"], gd=gd(lv), gdh=gdh(lv)), *grp(sizes[lv]))
                a, b = b, a
            names[lv] = [a, b]

        for _cycle in range(cycles):
            for lv in range(L - 1):                           # down: smooth, hand the rest of the error to the coarser level
                smooth(lv, MG["pre"])
                D(self._run("mg_restrict", samplers=[("prs", names[lv][0]), ("rhs", rhs[lv]), ("sol", sol[lv])], images=[("dst", rhs[lv + 1])],
                            N=fl(sizes[lv]), NC=fl(sizes[lv + 1]), h2=float(4 ** lv), hs=hs, gd=gd(lv), gdh=gdh(lv)), *grp(sizes[lv + 1]))
                self.tex[names[lv + 1][0]].clear(format="FLOAT", value=(0.0,))
            smooth(L - 1, MG["coarse"])
            for lv in range(L - 2, -1, -1):                   # up: add the coarse correction, smooth what it brings in
                a, b = names[lv]
                D(self._run("mg_correct", samplers=[("prs", a), ("crs", names[lv + 1][0])], images=[("dst", b)],
                            N=fl(sizes[lv]), NT=fl(full[lv + 1])), *grp(sizes[lv]))
                names[lv] = [b, a]
                smooth(lv, MG["post"])
        return names[0][0]

    def _step_masks(self, g):
        """Masks erase what is inside them"""
        if not self.mask_names:
            return
        N, D = self.Nf, gpu.compute.dispatch
        if "kill" not in self.tex:
            self.tex["kill"] = _new_tex(self.N, format="R32F")
        D(self._run("clear", images=[("dst", "kill")], N=N), *g)
        count, width = self._upload_points(self.mask_names, self.mpoints_local, self.mpoints_owner, "mpts")
        D(self._run("splat", samplers=[("pts", "mpts")], images=[("dst", "kill")], N=N, count=count, width=width, fp=2), (count + 63) // 64, 1, 1)
        D(self._run("erase", samplers=[("kill", "kill")], images=[("scal", "scal")], N=N), *g)

    def _step_particles(self, s, dt, on, vs):
        """Sparks, embers, ash, debris: spawn, move, hit things, leave trails (read by the next step)"""
        N, D = self.Nf, gpu.compute.dispatch
        systems = particle_systems(s)
        trails = [x for x in systems if _trails(x[1])]             # (also: puffs where the particles hit something)
        if trails:
            if "trail" not in self.tex:
                t = gpu.types.GPUTexture(self.N, format="RGBA32F")
                t.filter_mode(False)
                self.tex["trail"] = t
            self.tex["trail"].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
        else:
            self.tex.pop("trail", None)
        vmin = min(vs)
        spts, sn, sw, rate_k, svel = "pts", self.npts, float(self.wpts), 1.0, None
        al = self.attr_live
        if systems and al is not None and (not np.all(al[0][:, 3] == 1.0) or al[3][:, 3].any() or not np.all(al[4][:, 0] == 1.0)):
            # tf_particles: sparks are born on points picked by their weight, as many as the weights add up to;
            # tf_particle_velocity / tf_particle_life: what they start with
            wgt = al[0][:, 3]
            tot = float(wgt.sum())
            rate_k = tot / max(len(wgt), 1)
            if tot > 0.0:
                kk = min(4096, len(wgt))
                idx = self.spawn_rng.choice(len(wgt), kk, p=wgt / tot)
                rows = ((kk + 255) // 256) * 256
                buf = np.zeros((rows, 4), np.float32)
                buf[:kk, :3] = self.pts_vox[idx]
                buf[:kk, 3] = np.maximum(al[4][idx, 0], 1e-3)
                self.tex["spawn_pts"] = gpu.types.GPUTexture((256, rows // 256), format="RGBA32F", data=gpu.types.Buffer("FLOAT", buf.size, buf.ravel()))
                spts, sn, sw = "spawn_pts", kk, 256.0
                if al[3][:, 3].any():
                    vb = np.zeros((rows, 4), np.float32)
                    vb[:kk] = al[3][idx]
                    self.tex["spawn_vel"] = gpu.types.GPUTexture((256, rows // 256), format="RGBA32F", data=gpu.types.Buffer("FLOAT", vb.size, vb.ravel()))
                    svel = "spawn_vel"
        for k, ps in systems:
            pp, pv = self._ensure_particles(k)
            self.pfrac[k] = self.pfrac.get(k, 0.0) + ps.live_particle_rate * dt * on * rate_k
            born = min(int(self.pfrac[k]), PCOUNT)
            self.pfrac[k] -= born
            cur = self.pcursor.get(k, 0)
            sp = ps.live_particle_spread                       # 0.5: the bias the particles always had (1.5); 1: none (every way)
            gmode = {"NONE": 0.0, "BOX": 1.0, "HEIGHT": 2.0}[ps.live_particle_ground]
            gz = 0.0
            if gmode == 2.0:                                   # world height -> voxels of the box (its Z axis)
                dom = bpy.data.objects[self.domain_name]
                loc = dom.matrix_world.inverted() @ Vector((dom.matrix_world.translation.x, dom.matrix_world.translation.y, ps.live_particle_ground_height))
                gz = (loc.z - self.bmin[2]) * self.Nf[2] / self.bsize[2]
            D(self._run("particles", samplers=[("vel", "vel"), ("solid", "solid"), ("pts", spts), ("svel", svel or spts)],
                        images=[("ppos", pp), ("pvel", pv), ("pimp", "pimp")],
                        N=N, dt=dt, time=self.time + k * 17.3 + _seed_offset(self.seed), spawn=(cur, born, PCOUNT, sn),
                        motion=(ps.live_particle_follow, ps.live_particle_gravity / vmin, ps.live_particle_flutter / vmin,
                                1.0 if s.live_follow else 0.0),
                        birth=(ps.live_particle_speed / vmin, ps.live_particle_life, sw, 1.5 * (1.0 - sp) / max(sp, 0.02) * 1.0),
                        hit=(ps.live_particle_bounce, ps.live_particle_friction, 1.0 if svel else 0.0, ps.live_particle_start_flow),
                        gnd=(gmode, gz, 1.0 if ps.live_particle_collide else 0.0, 1.0 if ps.live_particle_die else 0.0)), PCOUNT // 64, 1, 1)
            self.pcursor[k] = (cur + born) % PCOUNT
            puff = ps.live_particle_impact_smoke > 0.0 or ps.live_particle_impact_fire > 0.0
            if ps.live_particle_impact_sparks > 0.0 or puff:   # what the hits of this step leave behind
                D(self._run("pimpact", samplers=[("pimp", "pimp")], images=[("ppos", pp), ("pvel", pv), ("trail", "trail" if puff else "pimp3")],
                            N=N, count=PCOUNT, dt=dt, time=self.time + k * 5.1 + _seed_offset(self.seed),
                            amt=(ps.live_particle_impact_sparks, ps.live_particle_impact_smoke, min(1.0, ps.live_particle_impact_fire),
                                 ps.live_particle_impact_scatter),
                            lim=(ps.live_particle_impact_speed / vmin, 0.0, 0.0, 0.0)), PCOUNT // 64, 1, 1)
            if ps.live_particle_trail_smoke > 0.0 or ps.live_particle_trail_heat > 0.0 or ps.live_particle_trail_fuel > 0.0:
                sm, ht, fu = ps.live_particle_trail_smoke, ps.live_particle_trail_heat, ps.live_particle_trail_fuel
                amt = (sm * 4.0 + fu, min(1.0, fu), min(1.0, ht), 0.0)     # smoke (per second), burning fuel, heat
                D(self._run("ptrail", samplers=[("ppos", pp), ("pvel", pv)], images=[("dst", "trail")], N=N, count=PCOUNT, dt=dt, amt=amt),
                  PCOUNT // 64, 1, 1)

    def read_particles(self, slot=0):
        """(alive positions in world space, heat 0..1, particle id) of particle system slot"""
        pp, pv = _pkeys(slot)
        if pp not in self.tex:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        P = np.frombuffer(self.tex[pp].read(), np.float32).reshape(-1, 4)
        V = np.frombuffer(self.tex[pv].read(), np.float32).reshape(-1, 4)
        alive = P[:, 3] > 0.0
        ids = np.nonzero(alive)[0].astype(np.float32)        # the slot: the same particle keeps it while it lives
        P, V = P[alive], V[alive]
        dom = bpy.data.objects[self.domain_name]
        local = np.array(self.bmin, np.float32) + P[:, :3] / np.array(self.Nf, np.float32) * np.array(self.bsize, np.float32)
        m = np.array(dom.matrix_world, np.float32)
        return local @ m[:3, :3].T + m[:3, 3], np.clip(P[:, 3] / np.maximum(V[:, 3], 1e-6), 0.0, 1.0).astype(np.float32), ids

    def voxel_size(self):
        return Vector(self.bsize[i] / self.N[i] for i in range(3))

    def read_velocity(self):
        """(nz, ny, nx, 3) numpy array: velocity in voxels per second"""
        nx, ny, nz = self.Nc
        v = np.frombuffer(self.tex["vel"].read(), dtype=np.float32).reshape(nz, ny, nx, 4)[..., :3]
        if self.h > 1:                                      # Fine Smoke: the flow cell's velocity for each of its voxels
            v = v.repeat(self.h, 0).repeat(self.h, 1).repeat(self.h, 2)
        return np.ascontiguousarray(v)

    def read_dye(self):
        """(nz, ny, nx, 4) dye: rgb x weight, weight; None when no emitter has its own smoke colour"""
        if "dye" not in self.tex:
            return None
        arr = np.frombuffer(self.tex["dye"].read(), dtype=np.float32)
        return arr.reshape(self.N[2], self.N[1], self.N[0], 4)

    def read_scalars(self):
        """(nz, ny, nx, 4) numpy array of density, temperature, fuel, flame"""
        arr = np.frombuffer(self.tex[self.view].read(), dtype=np.float32)
        return arr.reshape(self.N[2], self.N[1], self.N[0], 4)

    def save_state(self):
        """-> (arrays, info): what the next step reads from the last one, to go on later exactly from here (a cancelled bake).
        The other textures are rebuilt or cleared by every step"""
        keys = ["vel", "scal", "p"] + [k for k in ("dye", "trail") if k in self.tex]
        keys += [k for slot in range(4) for k in _pkeys(slot) if k in self.tex]
        arrays = {k: np.frombuffer(self.tex[k].read(), dtype=np.float32).copy() for k in keys}
        rng = self.eddy_rng
        info = dict(formats={k: self.tex[k].format for k in keys}, frame=self.frame, time=self.time,
                    pcursor={str(k): v for k, v in self.pcursor.items()}, pfrac={str(k): v for k, v in self.pfrac.items()},
                    shift=list(self.shift), follow_offset=list(self.follow_offset) if self.follow_offset is not None else None,
                    follow_target=self.follow_target, spawn_rng=self.spawn_rng.bit_generator.state,
                    eddy_rng=rng.bit_generator.state if rng is not None else None,
                    eddies={n: [{k: list(v) if isinstance(v, Vector) else v for k, v in e.items()} for e in st]
                            for n, st in self.eddy_state.items()})
        return arrays, info

    def load_state(self, arrays, info):
        """The other half of save_state: same grid size (N) as when it was saved"""
        for k, arr in arrays.items():
            part = k.startswith(("ppos", "pvel"))
            size = (128, PCOUNT // 128) if part else self._size(k)
            fmt = info["formats"][k]
            if arr.size != size[0] * size[1] * (size[2] if len(size) > 2 else 1) * (4 if fmt.startswith("RGBA") else 1):
                raise ValueError(f"texture {k} has another size")
            t = gpu.types.GPUTexture(size, format=fmt, data=gpu.types.Buffer("FLOAT", arr.size, arr.astype(np.float32).ravel()))
            if not part:                               # (as made in _alloc / step: trails are read voxel by voxel)
                t.filter_mode(k != "trail")
            self.tex[k] = t
        self.act, self.act_tex, self.occ, self.occ_ok, self.mask_from, self.solid_used, self.wrote = None, None, None, False, None, True, {}
        self.frame, self.time = info["frame"], info["time"]
        self.pcursor = {int(k): v for k, v in info["pcursor"].items()}
        self.pfrac = {int(k): v for k, v in info["pfrac"].items()}
        self.shift = list(info["shift"])
        self.follow_offset = Vector(info["follow_offset"]) if info["follow_offset"] is not None else None
        self.follow_target = info["follow_target"]
        self.spawn_rng.bit_generator.state = info["spawn_rng"]
        if info["eddy_rng"] is not None:
            self.eddy_rng = np.random.default_rng(7)
            self.eddy_rng.bit_generator.state = info["eddy_rng"]
        self.eddy_state = {n: [{k: Vector(v) if k in ("pos", "drift", "axis") else v for k, v in e.items()} for e in st]
                           for n, st in info["eddies"].items()}
        self.light_key = None


# ---------------------------------------------------------------- drawing
_BOX = None


def _box_batch(sh):
    global _BOX
    if _BOX is None:
        v = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
        f = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
        _BOX = batch_for_shader(sh, "TRIS", {"pos": v}, indices=f)
    return _BOX


RAMP_GROUP = "SloppyFire Ramps"
FLAME_RAMP = [(0.0, (0.0, 0.0, 0.0, 0.0)), (0.25, (0.5, 0.04, 0.0, 1.0)), (0.55, (1.0, 0.3, 0.02, 1.0)),
              (0.85, (1.0, 0.65, 0.15, 1.0)), (1.0, (1.0, 0.92, 0.7, 1.0))]
SMOKE_RAMP = [(0.0, (0.42, 0.41, 0.4, 1.0)), (1.0, (0.14, 0.13, 0.12, 1.0))]
_RAMP_TEX = {}    # ramp signature -> its texture


def _set_ramp(ramp, stops):
    el = ramp.elements
    while len(el) > 1:
        el.remove(el[-1])
    el[0].position, el[0].color = stops[0]
    for pos, col in stops[1:]:
        el.new(pos).color = col


def _ramps(s, create=False):
    """The node group that holds the flame and smoke colour ramps of these settings (nodes 'flame', 'smoke'); None if not made yet"""
    ng = s.live_ramps
    if ng is None:
        if not create:
            return None
        ng = bpy.data.node_groups.new(RAMP_GROUP, "ShaderNodeTree")
        ng.use_fake_user = True
        s.live_ramps = ng
    for key, stops in (("flame", FLAME_RAMP), ("smoke", SMOKE_RAMP)):
        if key not in ng.nodes:
            n = ng.nodes.new("ShaderNodeValToRGB")
            n.name = n.label = key
            _set_ramp(n.color_ramp, stops)
    return ng


def _ramp_nodes(s):
    ng = _ramps(s)
    if ng is None or "flame" not in ng.nodes or "smoke" not in ng.nodes:
        return None
    return ng.nodes["flame"].color_ramp, ng.nodes["smoke"].color_ramp


def _ramp_sig(s):
    rn = _ramp_nodes(s)
    return None if rn is None else tuple((r.interpolation, r.color_mode, r.hue_interpolation,
                                          tuple((round(e.position, 5), tuple(round(c, 5) for c in e.color)) for e in r.elements))
                                         for r in rn)


def _ramp_texture(s):
    """256 x 2 texture: row 0 the flame ramp, row 1 the smoke ramp; made once per look of the ramps (each fire has its own)"""
    rn = _ramp_nodes(s)
    sig = _ramp_sig(s)
    tex = _RAMP_TEX.get(sig)
    if tex is None:
        if len(_RAMP_TEX) > 32:
            _RAMP_TEX.clear()
        data = []
        for r in (rn or (None, None)):
            for i in range(256):
                data.extend(r.evaluate(i / 255.0) if r else (1.0, 1.0, 1.0, 1.0))
        t = gpu.types.GPUTexture((256, 2), format="RGBA32F", data=gpu.types.Buffer("FLOAT", len(data), data))
        t.filter_mode(True)
        tex = _RAMP_TEX[sig] = t
    return tex


def _scene_lamps(s, center):
    """-> (used, dropped): the up to 4 visible lamps that light the smoke most at the fire's centre, strongest first"""
    if not s.live_scene_lights:
        return [], []
    lamps = []
    for o in bpy.context.view_layer.objects:
        if o.type != "LIGHT" or not o.visible_get() or o.data.energy <= 0.0:
            continue
        L = o.data
        e = L.energy if L.type == "SUN" else L.energy / (4.0 * math.pi * max((o.matrix_world.translation - center).length_squared, 1e-4))
        lamps.append((e, o))
    lamps.sort(key=lambda x: -x[0])
    return [o for _e, o in lamps[:4]], [o.name for _e, o in lamps[4:]]


_LIGHT_OVERRIDE = []
LIGHT_NORM = 0.5    # irradiance 2 W/m^2 (a Sun of strength 2, a 1000 W Point 6 m away) lights the smoke fully


def _lights(box, s):
    """The lamps that light the smoke: [(kind, world position or direction towards it, colour x strength, cone axis, cone)].
    kind "POINT" (Point / Spot / Area) or "SUN". With no usable lamp: the Light Direction key light"""
    if _LIGHT_OVERRIDE:                                  # sprite export: six-way maps light from one side at a time
        return _LIGHT_OVERRIDE
    used, _dropped = _scene_lamps(s, box @ Vector((0.5, 0.5, 0.5)))
    out = []
    for o in used:
        L, m = o.data, o.matrix_world
        c = Vector(L.color) * (L.energy * s.live_scene_gain * LIGHT_NORM)
        if L.type == "SUN":
            out.append(("SUN", (m.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized(), c, Vector(), (-2.0, 0.0)))
            continue
        axis = (m.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        cone = (math.cos(L.spot_size * 0.5), L.spot_blend) if L.type == "SPOT" else (0.0, 1.0) if L.type == "AREA" else (-2.0, 0.0)
        out.append(("POINT", m.translation.copy(), c / (4.0 * math.pi), axis, cone))
    if not out:
        out.append(("SUN", Vector(s.live_light_dir).normalized(), Vector((1.0, 1.0, 1.0)) * (1.0 - s.live_ambient), Vector(), (-2.0, 0.0)))
    return out


_FIELDS = {}   # (path, z fastest, mtime) -> 3D texture


def _read_fga(path, z_fastest=False):
    """.fga vector field (text): nx, ny, nz, min xyz, max xyz, then nx*ny*nz vectors, x fastest. -> (nz, ny, nx, 3)"""
    with open(path) as fh:
        vals = np.array([float(t) for t in fh.read().replace("\n", ",").split(",") if t.strip()], np.float32)
    n = [int(v) for v in vals[:3]]
    if min(n) < 1 or max(n) > 256:
        raise ValueError("bad size %s (1..256 per side)" % n)
    vec = vals[9:9 + n[0] * n[1] * n[2] * 3].reshape(-1, 3)
    if len(vec) < n[0] * n[1] * n[2]:
        raise ValueError("file too short")
    if z_fastest:
        return np.ascontiguousarray(vec.reshape(n[0], n[1], n[2], 3).transpose(2, 1, 0, 3))
    return vec.reshape(n[2], n[1], n[0], 3)


def _field_texture(f):
    path = bpy.path.abspath(f.filepath)
    if not path or not os.path.isfile(path):
        return None
    key = (path, f.z_fastest, os.path.getmtime(path))
    if key not in _FIELDS:
        _FIELDS.clear()
        try:
            a = _read_fga(path, f.z_fastest)
        except (OSError, ValueError) as e:
            print("Sloppy Fire: vector field %s skipped: %s" % (path, e))
            _FIELDS[key] = None
            return None
        nz, ny, nx = a.shape[:3]
        buf = np.zeros((nz, ny, nx, 4), np.float32)
        buf[..., :3] = a
        t = gpu.types.GPUTexture((nx, ny, nz), format="RGBA32F", data=gpu.types.Buffer("FLOAT", buf.size, buf.ravel()))
        t.filter_mode(True)
        _FIELDS[key] = t
    return _FIELDS[key]


_DUMMY = {}


def _dummy3d():
    if "t" not in _DUMMY:
        _DUMMY["t"] = gpu.types.GPUTexture((1, 1, 1), format="RGBA32F")
        _DUMMY["t"].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
    return _DUMMY["t"]


MASK_MODES = ("NONE", "DENSITY", "TEMPERATURE", "FLAME")
# 16 bit floats for the grids below: in-between results, made and used up within one step (13% faster, a quarter less GPU
# memory; 1-2% less smoke). The grids that build up over the steps stay 32 bit: in 16 bit the tiny change one substep makes
# is rounded away (16 bit velocity: the gas 16% slower; 16 bit smoke: 4% less of it). The pressure grids stay 32 bit too
HALF_GRIDS = ("hat", "velh", "crl", "crl2", "light", "shad")
FINE_FP = 3       # Fine Smoke: the emitters fill 3 x 3 x 3 voxels around each point (as much fuel as 2 x 2 x 2 flow cells give: measured)
FINE_EXPANSION = 1.15   # Fine Smoke: few substeps on one grid blow a blast up a little more than they should, the finer smoke does not: about the same size again (measured)
FLOW_GRIDS = ("vel", "vel2", "velh", "crl", "crl2", "nbr", "div", "p", "p2", "solidc")   # Fine Smoke: these have the flow's (half) size
MG = dict(pre=2, post=2, coarse=16, omega=6.0 / 7.0, levels=6)   # multigrid pressure: smoothing per level down / up, on the coarsest level
_UBOS = {}   # one uniform buffer per fire, kept alive: freeing it while the GPU still reads it crashes Blender


def _lights_ubo(key, box, lights, s, dye=False, mode=0.0, fdt=0.0, baked=False):
    d = np.zeros(16 + 16 * 3 + 16, np.float32)
    d[:16] = [box[r][c] for c in range(4) for r in range(4)]                  # column-major mat4
    for i, (kind, v, col, axis, cone) in enumerate(lights):
        d[16 + i * 4:20 + i * 4] = (*v, 2.0 if kind == "SUN" else 1.0)
        d[32 + i * 4:36 + i * 4] = (*axis, cone[0])
        d[48 + i * 4:52 + i * 4] = (*col, cone[1])
    d[64] = len(lights)
    d[65] = 0.0 if baked else s.live_edge_fade           # a bake has the fade in its grids already
    d[66] = 1.0 if dye else 0.0
    d[67] = mode
    d[68:72] = (s.live_density_contrast, float(MASK_MODES.index(s.live_emission_mask)), s.live_emission_mask_amount, s.live_transmit)
    d[72:75] = s.live_transmit_color
    d[75] = fdt
    d[76:80] = (float(s.live_pixelate), s.live_ray_quality, 0.0 if baked else s.live_bottom_fade, s.live_cracks)
    ubo = _UBOS.get(key)
    if ubo is None:
        ubo = _UBOS[key] = gpu.types.GPUUniformBuf(d)
    else:
        ubo.update(d)
    return ubo


def _box(dom, sim):
    """The domain's [0,1]^3 grid space -> world"""
    return dom.matrix_world @ Matrix.Translation(sim.bmin) @ Matrix.Diagonal((*sim.bsize, 1.0))


def _update_light(sim, box, s, force=False):
    """Recompute the light texture (shadow + inner glow) when the smoke, the light or the look changed"""
    vox = Vector(sim.Nf)
    srcs = []
    for kind, v, *_rest in _lights(box, s):
        if kind == "POINT":
            q = box.inverted() @ v                                     # world -> box [0,1] -> voxels
            srcs.append((q.x * vox.x, q.y * vox.y, q.z * vox.z, 1.0))
        else:
            q = box.to_3x3().inverted() @ v
            q = Vector((q.x * vox.x, q.y * vox.y, q.z * vox.z))
            srcs.append((*q.normalized(), 2.0) if q.length > 1e-9 else (0.0, 0.0, 1.0, 0.0))
    srcs += [(0.0, 0.0, 0.0, 0.0)] * (4 - len(srcs))
    k = s.live_smoke_density * s.live_shadow
    radius = s.live_glow_radius * max(sim.Nf) / 128.0          # the radius is set in voxels at Mid quality
    gl = (1.0 if s.live_glow else 0.0, radius, s.live_glow_detail, 1.0 if s.live_shadow > 0.0 else 0.0)
    rel = s.live_relief_size * max(sim.Nf) / 128.0 if s.live_relief > 0.0 or s.live_cracks > 0.0 else 0.0
    key = (sim.frame, *(round(x, 3) for src in srcs for x in src), round(k, 4), *(round(x, 3) for x in gl), round(rel, 3))
    if key == sim.light_key and not force:
        return
    sim.light_key = key
    g, blocks = [((n + 1) // 2 + GROUP - 1) // GROUP for n in sim.N], None
    if sim.act is not None and not force and s.live_filter_motion_blur <= 0.0:                      # only where there is gas to light (force: a bake reads the whole grid)
        blocks, rows = sim.act_tex
        g = [BLOCK_ROW, rows, 1]
    gpu.compute.dispatch(sim._run("light", samplers=[("scal", sim.view)], images=[("dst", "light"), ("shad", "shad")], blocks=blocks, N=sim.Nf,
                                  k=(k, rel, 0.0, 0.0), gl=gl, l0=srcs[0], l1=srcs[1], l2=srcs[2], l3=srcs[3]), *g)


def read_fire_light(sim, box, s):
    """The inner-glow grid at full resolution, (nz, ny, nx) numpy (the light texture has half the resolution)"""
    _update_light(sim, box, s, force=True)
    nx, ny, nz = sim.N
    h = np.frombuffer(sim.tex["light"].read(), dtype=np.float32).reshape((nz + 1) // 2, (ny + 1) // 2, (nx + 1) // 2, 4)[..., 1]
    return np.ascontiguousarray(h.repeat(2, 0).repeat(2, 1).repeat(2, 2)[:nz, :ny, :nx])


def draw():
    sc = bpy.context.scene
    vols = _baked_volumes(sc) if sc.sloppy_fire.live_show_bake else []
    if not SIMS and not vols:
        return
    rv3d = bpy.context.region_data
    if rv3d is None:
        return
    view_inv = rv3d.view_matrix.inverted()
    vp = gpu.state.viewport_get()
    fb = gpu.state.active_framebuffer_get()
    live = [(name, sim, dom) for name, sim in list(SIMS.items()) if (dom := bpy.data.objects.get(name)) is not None and dom.visible_get()]
    # scene depth, read back once per redraw: only the part of the screen the boxes cover (the read-back is the cost).
    # Sparks fly out of the box and baked volumes have no box mesh: the whole viewport then
    x0, y0, x1, y1 = 0, 0, vp[2], vp[3]
    if not vols and not any(particle_systems(fire_settings(dom)) for _n, _s, dom in live) and live:
        P = rv3d.perspective_matrix
        cs = [P @ (dom.matrix_world @ Vector(c)).to_4d() for _n, _s, dom in live for c in dom.bound_box]
        if all(c.w > 1e-4 for c in cs):                       # (a corner behind the eye: no simple rectangle)
            xs = [(c.x / c.w * 0.5 + 0.5) * vp[2] for c in cs]
            ys = [(c.y / c.w * 0.5 + 0.5) * vp[3] for c in cs]
            x0, y0 = max(0, int(min(xs)) - 2), max(0, int(min(ys)) - 2)
            x1, y1 = min(vp[2], int(max(xs)) + 3), min(vp[3], int(max(ys)) + 3)
    if x1 <= x0 or y1 <= y0:                                  # off screen
        x0, y0, x1, y1 = 0, 0, 1, 1
    dbuf = fb.read_depth(vp[0] + x0, vp[1] + y0, x1 - x0, y1 - y0)
    dtex = gpu.types.GPUTexture((x1 - x0, y1 - y0), format="R32F", data=gpu.types.Buffer("FLOAT", (x1 - x0) * (y1 - y0), dbuf))
    dorg = (float(x0), float(y0))
    for name, sim, dom in live:
        cam_world = view_inv.translation if rv3d.is_perspective else view_inv.translation + view_inv.to_3x3() @ Vector((0, 0, 1e4))
        _draw_sim(name, sim, dom, bpy.context.scene.sloppy_fire, rv3d.perspective_matrix, cam_world, vp, dtex, dorg=dorg)
    for vol in vols:                    # baked playback
        if vol.hide_viewport or vol.data.get(LIVE_TAG + "_none"):
            continue
        bv = BAKED.get(vol.name)
        if bv is None or bv.N != tuple(vol[LIVE_TAG + "_grid"]):
            bv = BAKED[vol.name] = _BakedView(vol)
        try:
            bv.load(vol, sc.frame_current, fire_settings(vol))
        except Exception as e:          # a missing / broken file: draw nothing rather than break the viewport
            print("Sloppy Fire: baked playback", e)
            continue
        cam_world = view_inv.translation if rv3d.is_perspective else view_inv.translation + view_inv.to_3x3() @ Vector((0, 0, 1e4))
        _draw_sim(vol.name, bv, vol, sc.sloppy_fire, rv3d.perspective_matrix, cam_world, vp, dtex, particles=False)


def _draw_sim(name, sim, dom, s, persp, cam_world, vp, dtex, mode=0.0, fdt=0.0, particles=True, dorg=(0.0, 0.0)):
    """Draw one fire into the bound framebuffer: persp = projection @ view, cam_world = the eye (far away for orthographic)"""
    s = fire_settings(dom)
    sh = shaders()["draw"]
    box = _box(dom, sim)  # [0,1]^3 -> world
    cam = box.inverted() @ cam_world
    mvp = persp @ box
    sh.uniform_float("mvp", mvp)
    sh.uniform_float("imvp", mvp.inverted())
    sh.uniform_sampler("depth", dtex)
    view = dict(vp=tuple(float(v) for v in vp), cam=(*cam, 1.0), N=(*sim.Nf, max(sim.Nf)),
                look=(s.live_brightness, s.live_smoke_density, DEPTH_ZERO_TO_ONE, 1.0 if mode > 3.5 else s.live_light_intensity),
                tint=(*s.live_flame_color, 1.0),
                flm=(1.0 if s.live_flame_source == "TEMPERATURE" else 0.0, 0.3 * max(sim.Nf) / 256.0, s.live_flame_ramp_curve,
                     s.live_smoke_ramp_curve),
                dorg=(dorg[0], dorg[1], s.live_smoke_ramp_end, s.live_relief))
    fkey = (sim.frame, _filter_key(s))
    if sim.filter_key != fkey:         # filters changed while paused, or a new baked frame
        sim._filters(s)
    _update_light(sim, box, s)
    ramps = _ramp_nodes(s) is not None
    smoke_mode = {"FLAT": 0.0, "TEMPERATURE": 1.0, "DENSITY": 2.0}[s.live_smoke_mode] if ramps else 0.0
    view["smk"] = (*s.live_smoke_color, 0.0 if mode > 3.5 else s.live_ambient)   # six-way maps: only the one light
    view["lgt"] = (s.live_white_core, float(s.live_toon), s.live_glow_strength, 1.0 if s.live_glow else 0.0)
    view["rmp"] = (s.live_ramp_start, s.live_ramp_end, smoke_mode, 1.0 if ramps and s.live_flame_mode == "RAMP" else 0.0)
    vd = np.array([view[k] for k in VIEW_FIELDS], np.float32).ravel()
    vubo = _UBOS.get(("view", name))
    if vubo is None:
        vubo = _UBOS[("view", name)] = gpu.types.GPUUniformBuf(vd)
    else:
        vubo.update(vd)
    sh.uniform_block("V", vubo)
    sh.uniform_sampler("ramps", _ramp_texture(s))
    sh.uniform_sampler("lit", sim.tex["light"])
    sh.uniform_sampler("shad", sim.tex["shad"])
    dye = "dye" in sim.tex
    sh.uniform_sampler("dye", sim.tex["dye"] if dye else _dummy3d())
    sh.uniform_sampler("velt", sim.tex["vel"])
    sh.uniform_block("U", _lights_ubo(name, box, _lights(box, s), s, dye, mode, fdt, isinstance(sim, _BakedView)))
    sh.uniform_sampler("scal", sim.tex[sim.view])
    gpu.state.face_culling_set("FRONT")  # back faces: the ray starts at the camera even inside the box
    gpu.state.blend_set("ALPHA_PREMULT")
    gpu.state.depth_test_set("NONE")        # occlusion is done in the shader with the depth texture
    gpu.state.depth_mask_set(False)
    space = bpy.context.space_data
    if isinstance(sim, _BakedView) or not (bpy.context.scene.sloppy_fire.live_eevee_preview and space and space.shading.type in SHADED):   # else EEVEE draws the preview
        _box_batch(sh).draw(sh)
    gpu.state.face_culling_set("NONE")
    for slot, pset in particle_systems(s) if particles else ():
        pp, pv = _pkeys(slot)
        if pp not in sim.tex:
            continue
        ps = shaders()["part"]
        ps.uniform_float("mvp", mvp)
        ps.uniform_float("N", (*sim.Nf, 1.0))
        ps.uniform_float("vp", vp)
        kind = {"ASH": 1.0, "DEBRIS": 2.0}.get(pset.live_particles, 0.0)
        ps.uniform_float("look", (pset.live_particle_brightness, pset.live_particle_streak, kind, s.live_light_intensity * 0.8 + 0.2))
        ps.uniform_sampler("ppos", sim.tex[pp])
        ps.uniform_sampler("pvel", sim.tex[pv])
        ps.uniform_sampler("depth", dtex)
        dots = pset.live_particle_style == "DOT"
        ps.uniform_float("col0", (*pset.live_particle_color, 1.0 if pset.live_particle_color_mode == "CUSTOM" else 0.0))
        ps.uniform_float("col1", (*pset.live_particle_color_end, 1.0 if dots else 0.0))
        pxm = Vector(persp[1][:3]).length * vp[3] * 0.5   # pixels per metre at 1 m depth (the projection's vertical scale)
        ps.uniform_float("psz", (pxm, pset.live_particle_size, pset.live_particle_size_random, pset.live_particle_size_end))
        gpu.state.blend_set("ADDITIVE" if kind == 0.0 else "ALPHA")
        if dots:
            gpu.state.program_point_size_set(True)
            _part_batch(ps, points=True).draw(ps)
            gpu.state.program_point_size_set(False)
        else:
            gpu.state.line_width_set(2.0 if kind < 1.5 else 3.0)
            _part_batch(ps).draw(ps)
            gpu.state.line_width_set(1.0)
    gpu.state.blend_set("NONE")
    gpu.state.depth_test_set("NONE")


_PART = {}


def _part_batch(sh, points=False):
    """streaks: two vertices per particle (head, tail); dots: one"""
    if points not in _PART:
        if points:
            _PART[True] = batch_for_shader(sh, "POINTS", {"pid": np.arange(PCOUNT, dtype=np.float32), "end": np.zeros(PCOUNT, np.float32)})
        else:
            pid = np.repeat(np.arange(PCOUNT, dtype=np.float32), 2)
            end = np.tile(np.array([0.0, 1.0], np.float32), PCOUNT)
            _PART[False] = batch_for_shader(sh, "LINES", {"pid": pid, "end": end})
    return _PART[points]


BAKED = {}      # baked volume object name -> _BakedView


class _BakedView(LiveSim):
    """A finished bake drawn with the live renderer: the VDB of the current frame goes into the textures, no solver runs.
    The look (lights, ramps, glow, filters of the draw) still acts at once"""

    def __init__(self, vol):
        self.domain_name = vol.name
        self.N = tuple(int(n) for n in vol[LIVE_TAG + "_grid"])
        self.Nf = tuple(float(n) for n in self.N)
        self.vs = Vector(vol[LIVE_TAG + "_voxel"])
        self.bsize = Vector(self.N[i] * self.vs[i] for i in range(3))
        self.bmin = -self.vs * 0.5
        self.tex, self.frame, self.light_key, self.loaded, self.path = {}, 0, None, None, None
        self.wrote = {}
        self.shift = [0, 0, 0]
        for k in ("light", "shad"):
            t = _new_tex(tuple((v + 1) // 2 for v in self.N), format="RGBA32F")
            t.filter_mode(True)
            self.tex[k] = t
        self._put("scal", np.zeros((*self.N[::-1], 4), np.float32))
        self._put("vel", np.zeros((*self.N[::-1], 4), np.float32))

    def _put(self, key, arr):
        """(nz, ny, nx, 4) float32 -> an RGBA32F 3D texture"""
        t = gpu.types.GPUTexture(self.N, format="RGBA32F", data=gpu.types.Buffer("FLOAT", arr.size, np.ascontiguousarray(arr).ravel()))
        t.filter_mode(True)
        self.tex[key] = t

    def load(self, vol, frame, s):
        import openvdb as vdb

        v = vol.data
        f = min(max(frame, v.frame_start), v.frame_start + v.frame_duration - 1)
        path = re.sub(r"\d{4}\.vdb$", f"{f:04d}.vdb", bpy.path.abspath(v.filepath))
        if path == self.path:
            return
        self.path = path
        if not os.path.isfile(path):
            return
        grids = {g.name: g for g in vdb.readAll(path)[0]}
        nx, ny, nz = self.N

        def get(name, comps=1):
            a = np.zeros((nx, ny, nz, comps) if comps > 1 else (nx, ny, nz), np.float32)
            if name in grids:
                grids[name].copyToArray(a, ijk=(0, 0, 0))
            return a.transpose(2, 1, 0, 3) if comps > 1 else a.transpose(2, 1, 0)

        sc = np.zeros((nz, ny, nx, 4), np.float32)
        sc[..., 0], sc[..., 1], sc[..., 3] = get("density"), get("temperature"), get("flame")
        self._put("scal", sc)
        vel = np.zeros((nz, ny, nx, 4), np.float32)
        vel[..., :3] = get("velocity", 3) / np.array(self.vs, np.float32) / max(s.live_speed, 1e-3)   # m/s -> voxels per sim second
        self._put("vel", vel)
        if "dye" in grids:
            w = get("dye_weight")
            dye = np.zeros((nz, ny, nx, 4), np.float32)
            dye[..., :3], dye[..., 3] = get("dye", 3) * w[..., None], w
            self._put("dye", dye)
        else:
            self.tex.pop("dye", None)
        g = next(iter(grids.values()), None)
        if g is not None:                                   # follow domain: the box of this frame
            o = g.transform.indexToWorld((0, 0, 0))
            self.bmin = Vector(o) - self.vs * 0.5
        self.frame = f
        self.light_key = None


def _sim_hash(context, domain=None):
    """A fingerprint of everything that changes the simulation (not the look): stored with the bake, compared in the panel"""
    s = fire_settings(domain or find_live_domain(context))
    keys = (SLOPPYFIRE_PT_live_sim.props + SLOPPYFIRE_PT_live_forces.props + PARTICLE_PROPS
            + ("live_speed", "live_substeps", "live_pressure_solver", "live_pressure_cycles", "live_pressure_iterations", "live_half_precision", "live_fine_smoke", "live_quality", "live_edge_fade", "live_bottom_fade", "live_glow",
               "live_glow_strength", "live_glow_radius", "live_glow_detail") + FILTER_PROPS)
    vals = [repr(getattr(s, k, None)) for k in keys]
    vals += [repr([tuple(getattr(ps, k) for k in PARTICLE_PROPS) for ps in psystems_of(s)])]
    for o in context.scene.objects:
        f = getattr(o, "sloppy_fire_force", None)
        if f is not None and getattr(f, "kind", "NONE") != "NONE":
            vals.append(repr((o.name, tuple(getattr(f, k) for k in f.bl_rna.properties.keys() if k not in ("rna_type", "name")))))
        if o.get(LIVE_TAG + "_emitter") or getattr(o, "sloppy_fire_dye", False):
            vals.append(repr((o.name, getattr(o, "sloppy_fire_dye", False), tuple(getattr(o, "sloppy_fire_dye_color", ())))))
    for o in _field_objects(context.scene):                # Blender force fields
        fd = o.field
        vals.append(repr((o.name, fd.type, fd.strength, fd.flow, fd.size, fd.seed, fd.falloff_power, fd.use_max_distance, fd.distance_max,
                          fd.use_min_distance, fd.distance_min, fd.shape, fd.falloff_type, fd.linear_drag, fd.quadratic_drag,
                          tuple(round(v, 5) for r in o.matrix_world for v in r))))
    import hashlib
    return hashlib.md5("|".join(vals).encode()).hexdigest()[:12]


def _baked_volumes(scene):
    return [o for o in scene.objects if o.type == "VOLUME" and o.get(LIVE_TAG + "_baked") and o.get(LIVE_TAG + "_grid")]


def _channelbags(idb):
    """The channel bags of idb's action that animate idb (Blender 5 layered actions)"""
    ad = getattr(idb, "animation_data", None)
    act = ad.action if ad else None
    if act is None:
        return []
    slot = ad.action_slot
    return [cb for layer in act.layers for strip in layer.strips for cb in strip.channelbags
            if slot is None or getattr(cb, "slot", None) is None or cb.slot == slot]


def _copy_fcurve(fc, ob):
    """Copy an animation curve of a scene setting to the same setting of the fire ob (its keys, handles, interpolation)"""
    ad = ob.animation_data or ob.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(f"{ob.name}Action")
    new = ad.action.fcurve_ensure_for_datablock(ob, fc.data_path, index=fc.array_index)
    new.keyframe_points.clear()
    new.keyframe_points.add(len(fc.keyframe_points))
    for a, b in zip(fc.keyframe_points, new.keyframe_points):
        for k in ("co", "handle_left_type", "handle_right_type", "handle_left", "handle_right", "interpolation", "easing",
                  "back", "amplitude", "period"):
            setattr(b, k, getattr(a, k))
    new.extrapolation = fc.extrapolation
    new.update()


def _migrate_per_fire():
    """Files from before each fire had its own settings: every fire (and bake) gets a copy of the scene's settings, its colour
    ramps and particle systems, and the animation keys of the scene's settings move to the fires. The file looks as before"""
    legacy = bpy.data.node_groups.get(RAMP_GROUP)
    for sc in bpy.data.scenes:
        tf = getattr(sc, "sloppy_fire", None)
        if tf is None:
            continue
        if tf.live_ramps is None and legacy is not None and not any(o.sloppy_fire.live_ramps == legacy for o in bpy.data.objects):
            tf.live_ramps = legacy                      # the ramps all fires shared: now the scene's (the next fire starts with them)
        fires = [o for o in sc.objects if (o.get(LIVE_TAG) or o.get(LIVE_TAG + "_baked")) and not o.get(OWN_SETTINGS)]
        if not fires:
            continue
        curves = [(cb, fc) for cb in _channelbags(sc) for fc in cb.fcurves
                  if fc.data_path.startswith("sloppy_fire.live_") and fc.data_path.split(".", 1)[1] not in SCENE_PROPS]
        for o in fires:
            copy_settings(tf, o.sloppy_fire)
            if o.get(LIVE_TAG):
                for _cb, fc in curves:
                    _copy_fcurve(fc, o)
            o[OWN_SETTINGS] = True
        for cb, fc in curves:                           # the fires have them now
            cb.fcurves.remove(fc)
        print(f"Sloppy Fire: {len(fires)} fire(s) in scene '{sc.name}' got their own settings (from the scene's)")


@bpy.app.handlers.persistent
def _load_post(_dummy):
    """A file with a bake: Baked Playback draws it without the user starting anything. Files from before Preset in Use: the preset
    shown in the list is the one the settings came from. The previous file's simulations are freed: their objects are gone,
    and a domain of the same name in the new file must not pick up the old one's state"""
    BAKED.clear()
    for sim in SIMS.values():
        try:
            sim.free()
        except Exception:
            pass
    SIMS.clear()
    _PLAYING.clear()
    _EMITTERS.clear()
    for o in bpy.data.objects:
        if o.get(LIVE_TAG):
            _track_emitters(o)
    try:
        _migrate_per_fire()
    except Exception as e:                                  # never stop a file from opening
        print("Sloppy Fire: converting the file's fires failed:", e)
    for sc in bpy.data.scenes:
        tf = getattr(sc, "sloppy_fire", None)
        if tf is not None and not tf.live_preset_used and tf.live_preset in PRESETS:
            tf.live_preset_used = tf.live_preset
    try:
        scene = bpy.context.scene
        if scene is not None and scene.sloppy_fire.live_show_bake and _baked_volumes(scene):
            _ensure_draw_handler()
            _redraw()
    except (AttributeError, RuntimeError):
        pass


def _set_show_bake(self, context):
    for vol in _baked_volumes(context.scene):
        try:
            vol.hide_set(self.live_show_bake)          # one or the other: Blender's volume display or ours
        except RuntimeError:
            pass
    if not self.live_show_bake:
        BAKED.clear()
    _ensure_draw_handler()
    _redraw()


def _ensure_draw_handler():
    global _DRAW_HANDLE
    if _DRAW_HANDLE is None:
        _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW")
    global _STATUS_HANDLE
    if _STATUS_HANDLE is None:
        _STATUS_HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw_status, (), "WINDOW", "POST_PIXEL")


def _redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


# ---------------------------------------------------------------- playback: one sim step per timer tick
_PLAYING = set()


_TIMELINE_T = [0.0]   # fire time not yet turned into timeline frames (Play Timeline)


def _advance_timeline(scene, s, dt):
    """Play Timeline: move the timeline along with the fire (dt seconds of fire time), so animated emitters,
    Geometry Nodes simulation zones and Scene Time follow it. Not while the timeline plays by itself"""
    if not scene.sloppy_fire.live_play_timeline or any(w.screen and w.screen.is_animation_playing for w in bpy.context.window_manager.windows):
        return
    fps = scene.render.fps / scene.render.fps_base
    _TIMELINE_T[0] += dt
    n = int(_TIMELINE_T[0] * fps + 1e-6)
    if n:
        _TIMELINE_T[0] -= n / fps
        f = scene.frame_current + n
        _own_frame_set(scene, scene.frame_start if f > scene.frame_end else f)


_TL_DRIVE = {"on": False, "frame": 0}   # Play With Timeline: the timeline plays, each new frame steps the fire


def _timeline_playing():
    return any(w.screen and w.screen.is_animation_playing for w in bpy.context.window_manager.windows)


@bpy.app.handlers.persistent
def _playback_pre(scene, *_args):
    """The timeline starts playing: with Play With Timeline, the scene's live fires play with it, one step per frame"""
    s = scene.sloppy_fire
    if not s.live_timeline_play:
        return
    baked = {v.get(LIVE_TAG + "_baked") for v in _baked_volumes(scene)} if s.live_show_bake else set()
    doms = []
    for o in scene.objects:
        if o.get(LIVE_TAG) and o.name not in baked:        # a fire whose bake is shown plays the bake instead
            sim = SIMS.get(o.name)
            if not isinstance(sim, LiveSim) or (scene.frame_current == scene.frame_start and sim.frame > 0):
                new_sim(o, s)                              # from the first frame every fire starts from nothing, also those a
            doms.append(o.name)                            # fire played or restarted on its own (in the panel) left mid-burn
    if not doms:
        return
    _TL_DRIVE.update(on=True, frame=scene.frame_current)
    _PLAYING.update(doms)
    _ensure_draw_handler()
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick)


@bpy.app.handlers.persistent
def _playback_post(scene, *_args):
    if _TL_DRIVE["on"]:
        _TL_DRIVE["on"] = False
        _PLAYING.clear()
        _redraw()


_OWN_FRAME = [False]     # True while Sloppy Fire moves the timeline itself (Move Timeline, the bake): no restart then
_LAST_FRAME = [None]


def _own_frame_set(scene, f):
    """Set the frame for Sloppy Fire's own needs: going to the first frame does not restart the fires"""
    keep = _OWN_FRAME[0]
    _OWN_FRAME[0] = True
    try:
        scene.frame_set(f)
    finally:
        _OWN_FRAME[0] = keep


@bpy.app.handlers.persistent
def _frame_change(scene, *_args):
    last, _LAST_FRAME[0] = _LAST_FRAME[0], scene.frame_current
    if not _TL_DRIVE["on"]:
        # back to the first frame by hand (Jump to Start, a click in the timeline): the fires start again, as when playback loops
        if (not _OWN_FRAME[0] and scene.frame_current == scene.frame_start and last is not None and last != scene.frame_start):
            for o in scene.objects:
                if o.get(LIVE_TAG) and isinstance(SIMS.get(o.name), LiveSim):
                    new_sim(o, None)
            _redraw()
        return
    f = scene.frame_current
    n, _TL_DRIVE["frame"] = f - _TL_DRIVE["frame"], f
    for name in list(_PLAYING):
        sim = SIMS.get(name)
        if not isinstance(sim, LiveSim) or name not in bpy.data.objects:
            _PLAYING.discard(name)
            continue
        s = fire_settings(bpy.data.objects[name])
        if n < 0:                                          # looped back to the start: the fire starts again, like the animation
            if f == scene.frame_start:
                new_sim(bpy.data.objects[name], s)
            continue
        dt = s.live_speed / (scene.render.fps / scene.render.fps_base)
        t0 = time.perf_counter()
        for _ in range(min(n, 3)):                          # frames dropped to keep up: a few steps, not a backlog
            for _ in range(s.live_substeps):
                sim.step(s, dt / s.live_substeps)
        _STEP_MS[name] = (time.perf_counter() - t0) * 1000.0


def _tick():
    if not _PLAYING:
        return None
    scene = bpy.context.scene
    if _TL_DRIVE["on"]:                                    # the timeline steps the fire (_frame_change)
        return 1.0 / 30.0
    first = next((bpy.data.objects[n] for n in _PLAYING if n in bpy.data.objects), None)
    if first is not None:                                  # the timeline follows the first playing fire's speed
        _advance_timeline(scene, None, 1.0 / 24.0 * fire_settings(first).live_speed)
    for name in list(_PLAYING):
        sim = SIMS.get(name)
        if sim is None or name not in bpy.data.objects:
            _PLAYING.discard(name)
            continue
        s = fire_settings(bpy.data.objects[name])
        dt = 1.0 / 24.0 * s.live_speed
        t0 = time.perf_counter()
        for _ in range(s.live_substeps):
            sim.step(s, dt / s.live_substeps)
        _STEP_MS[name] = (time.perf_counter() - t0) * 1000.0
    _redraw()
    return 1.0 / 30.0


_STEP_MS = {}       # domain name -> milliseconds of its last step (shown in the status line)
_STATUS_HANDLE = None
_KEYMAPS = []


def _draw_status():
    """Bottom left of each 3D View: is the live fire playing, its step and speed, and that Esc pauses it"""
    ctx = bpy.context
    scene = ctx.scene
    s = getattr(scene, "sloppy_fire", None)
    if s is None or not s.live_show_status or not SIMS:
        return
    names = [n for n in SIMS if n in scene.objects and not isinstance(SIMS[n], _BakedView)]
    if not names:
        return
    playing = [n for n in names if n in _PLAYING]
    sim = SIMS[(playing or names)[0]]
    ui = ctx.preferences.system.ui_scale
    x = 22 * ui
    for r in ctx.area.regions:
        if r.type == "TOOLS" and r.width > 1 and ctx.preferences.system.use_region_overlap:
            x += r.width
    if playing:
        ms = max((_STEP_MS.get(n, 0.0) for n in playing), default=0.0)
        text, col = f"Sloppy Fire: playing, step {sim.frame}, {ms:.1f} ms  (Esc pauses)", (1.0, 0.62, 0.25, 1.0)
    else:
        text, col = f"Sloppy Fire: paused, step {sim.frame}  (Play in the sidebar)", (0.75, 0.78, 0.82, 1.0)
    if len(names) > 1:
        text += f"  [{len(playing)} of {len(names)} fires playing]"
    font = 0
    blf.size(font, 13 * ui)
    tw, th = blf.dimensions(font, text)
    y, pad = 12 * ui, 6 * ui
    x0, y0, x1, y1 = x - pad, y - pad, x + tw + pad, y + th + pad
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    sh.uniform_float("color", (0.05, 0.06, 0.08, 0.72))
    batch_for_shader(sh, "TRIS", {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}, indices=[(0, 1, 2), (0, 2, 3)]).draw(sh)
    if playing:                                               # a small ember dot: it plays
        sh.uniform_float("color", col)
        r, cx, cy = 3.5 * ui, x0 + pad * 0.5 - 1, (y0 + y1) * 0.5
        dot = [(cx + r * math.cos(a * math.pi / 8), cy + r * math.sin(a * math.pi / 8)) for a in range(16)]
        batch_for_shader(sh, "TRI_FAN", {"pos": [(cx, cy)] + dot + [dot[0]]}).draw(sh)
    gpu.state.blend_set("NONE")
    blf.position(font, x + (2 * ui if playing else 0), y, 0)
    blf.color(font, *col)
    blf.draw(font, text)


class SLOPPYFIRE_OT_live_pause_all(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_pause_all"
    bl_label = "Pause Live Fire"
    bl_description = "Pause every playing live fire (Esc while one plays)"

    @classmethod
    def poll(cls, context):
        return bool(_PLAYING)                                    # otherwise Esc does what it always does

    def execute(self, context):
        _PLAYING.clear()
        if _TL_DRIVE["on"] and _timeline_playing():
            bpy.ops.screen.animation_cancel(restore_frame=False)
        _redraw()
        for win in context.window_manager.windows:              # the Play / Pause button
            for a in win.screen.areas:
                a.tag_redraw()
        return {"FINISHED"}


def _objs(domain, key):
    return [bpy.data.objects[n] for n in domain.get(key, []) if n in bpy.data.objects]


def fit_domain(domain, s):
    """(Re)build the domain box around its emitters: Width x the emitters' size around them, Height x above them"""

    emitters = _objs(domain, "emitters")
    if not emitters:
        return
    bpy.context.view_layer.update()
    if s.live_fit_path and not s.live_follow:             # one box around the emitters at every frame of the animation
        sc = bpy.context.scene
        keep = sc.frame_current
        n = sc.frame_end - sc.frame_start
        boxes = []
        for f in sorted(set(range(sc.frame_start, sc.frame_end + 1, max(1, n // 24))) | {sc.frame_end}):
            _own_frame_set(sc, f)
            boxes.append(_fit_box(*_world_bounds(emitters), s, _jet(s, [o.name for o in emitters])))
        _own_frame_set(sc, keep)
        b0 = Vector(tuple(min(b[0][i] for b in boxes) for i in range(3)))
        b1 = Vector(tuple(max(b[1][i] for b in boxes) for i in range(3)))
    else:
        b0, b1 = _fit_box(*_world_bounds(emitters), s, _jet(s, [o.name for o in emitters]))
    c = (b0 + b1) * 0.5
    mesh = domain.data
    mesh.clear_geometry()
    mesh.from_pydata([(x, y, z) for z in (b0.z - c.z, b1.z - c.z) for y in (b0.y - c.y, b1.y - c.y) for x in (b0.x - c.x, b1.x - c.x)],
                     [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)], [])
    domain.matrix_world = Matrix.Translation(c)
    bpy.context.view_layer.update()


def _world_bounds(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def _cache_dir(name):
    """sloppy_fire_cache/<name> next to the .blend file (the system's temporary folder for an unsaved file)"""
    base = bpy.path.abspath("//") if bpy.data.filepath else tempfile.gettempdir()
    return os.path.join(base, "sloppy_fire_cache", bpy.path.clean_name(name))


def _jet(s, names):
    """The Jet in world space: with Jet Follows Rotation, turned by the first emitter's rotation (its local axes)"""
    j = Vector(s.live_jet)
    if s.live_jet_rotate and j.length > 0.0:
        ob = next((bpy.data.objects[n] for n in names if n in bpy.data.objects), None)
        if ob is not None:
            j = ob.matrix_world.to_quaternion() @ j
    return j


def _fit_box(lo, hi, s, jet=None):
    """World corners of the box around emitters with these bounds: Width x their size around, Height x above"""
    size = hi - lo
    span = max(math.sqrt(max(size.x, 0.01) * max(size.y, 0.01)), max(size) * 0.5, 0.1)   # the footprint: a long log is not a big fire
    if s.live_expansion > 0.8:
        span = max(span, max(size))                               # a blast grows with the whole emitter
    c = (lo + hi) / 2
    hx, hy = size.x * 0.5 + span * s.live_width * 0.5, size.y * 0.5 + span * s.live_width * 0.5   # room around it on each side
    half = max(hx, hy)
    z0, z1 = lo.z - span * 0.25, hi.z + span * s.live_height
    jet = Vector(s.live_jet) if jet is None else jet
    push = jet + Vector(s.live_wind) * 0.5                       # where the fire is blown to
    if push.length > 1e-6:
        d = push.normalized()
        if d.z < -0.7:                                            # pointing down (a rocket): the room goes below
            z0, z1 = lo.z - span * s.live_height, hi.z + span * 0.5
        horiz = Vector((d.x, d.y, 0.0))
        if horiz.length > 0.3:                                    # sideways: a longer box on that side
            c = c + Vector((horiz.x * hx, horiz.y * hy, 0.0)) * 0.75   # the emitter near the upwind wall
            half *= 1.4
            hx, hy = hx * 1.4, hy * 1.4
    if s.live_smoke_weight >= 8.0 and s.live_buoyancy <= 1.0:     # a heavy fluid falls and pools: down to the ground (z = 0)
        z0 = 0.0 if lo.z >= -1e-3 else lo.z - span * s.live_height      # below the ground: room below it
        z1 = hi.z + span * (s.live_height if jet.z > 0.5 else 0.75)   # a fountain needs room above too
    return Vector((c.x - hx, c.y - hy, z0)), Vector((c.x + hx, c.y + hy, z1))


GRID_MAX = 640          # Lock Fire Size: the most voxels along the longest side


def _box_length(domain):
    """The longest side of the domain box, in metres"""
    return max(domain.dimensions) if domain else 0.0


def _lock_fire_size(self, context):
    """Lock Fire Size on: remember the size of the box now, so the fire keeps it when the box changes"""
    if self.live_fire_size_lock:
        dom = self.id_data if isinstance(self.id_data, bpy.types.Object) else None
        if dom:
            self["live_fire_size"] = _box_length(dom)
    _restart_all(self)


def new_sim(domain, s, refit=False):
    """A fresh simulation for this domain (replaces the running one), with the fire's own settings"""
    s = fire_settings(domain)
    if refit and not domain.get(LIVE_TAG + "_manual_box"):
        fit_domain(domain, s)
    emitters = _objs(domain, "emitters")
    _track_emitters(domain)
    old = SIMS.pop(domain.name, None)
    if old:
        old.free()
    if not emitters:
        return None
    sim = SIMS[domain.name] = LiveSim(domain, emitters, s, _objs(domain, "colliders"))
    return sim


def find_live_domain(context):
    ob = context.active_object
    if ob and ob.get(LIVE_TAG):
        return ob
    if ob and ob.get(LIVE_TAG + "_baked"):
        return bpy.data.objects.get(ob[LIVE_TAG + "_baked"])
    if ob and (ob.get(LIVE_TAG + "_emitter") or "") in bpy.data.objects:     # (also a copy of an emitter: it starts from that fire's settings)
        return bpy.data.objects[ob[LIVE_TAG + "_emitter"]]
    doms = [o for o in context.scene.objects if o.get(LIVE_TAG)]   # else the scene's fire: a playing one, or the first
    return next((o for o in doms if o.name in _PLAYING), doms[0] if doms else None)


# ---------------------------------------------------------------- settings per fire
# Every fire keeps its own settings (domain.sloppy_fire), so a campfire and an explosion can burn side by side.
# The scene's settings (scene.sloppy_fire) are what the panels show while the scene has no fire: the next fire starts from them.
# A few settings are about the whole scene and its viewport, not one fire: they stay on the scene.
SCENE_PROPS = frozenset(("live_timeline_play", "live_play_timeline", "live_box_symmetric", "live_box_gizmo", "live_show_status",
                         "live_show_bake", "live_field_collection", "live_eevee_preview", "live_preview_rate"))
OWN_SETTINGS = LIVE_TAG + "_own_settings"   # on fires (and bakes) whose settings are their own: files from before are converted


def fire_settings(ob):
    """The settings of the fire ob (a domain), of a bake's fire while it exists (else the bake's own copy); None: the scene's"""
    if ob is None:
        return bpy.context.scene.sloppy_fire
    src = ob.get(LIVE_TAG + "_baked")
    if src and src in bpy.data.objects:
        return bpy.data.objects[src].sloppy_fire
    return ob.sloppy_fire


def active_settings(context):
    """The settings the panels show and change: the active fire's, or the scene's while it has no fire"""
    dom = find_live_domain(context)
    return dom.sloppy_fire if dom is not None else context.scene.sloppy_fire


def _owner_settings(s):
    """True when s is this fire's or that bake's, i.e. the same settings"""
    return lambda other: other is not None and other.as_pointer() == s.as_pointer()


def psystems_of(s):
    """The extra particle systems (2-4) that belong with the settings s: on the fire, or on the scene"""
    return getattr(s.id_data, "sloppy_fire_psystems", ())


def copy_settings(src, dst):
    """Copy a fire's settings to another (or the scene's to a new fire): values, keyed as stored (no updates run), its own
    copy of the colour ramps and the extra particle systems"""
    for k in LIVE_PROPS:
        if k in SCENE_PROPS or k == "live_ramps":
            continue
        if k in src.keys():
            dst[k] = src[k]
        elif k in dst.keys():
            del dst[k]
    ng = _ramps(src)
    dst.live_ramps = ng.copy() if ng is not None else None
    if dst.live_ramps is not None:
        dst.live_ramps.use_fake_user = True
    sp, dp = psystems_of(src), psystems_of(dst)
    if hasattr(dst.id_data, "sloppy_fire_psystems"):
        dp.clear()
        for ps in sp:
            n = dp.add()
            for k in ps.keys():
                n[k] = ps[k]


def sc_objs(context):
    return context.scene.objects


def _burns(ob):
    """ob is an emitter of a live fire. A copy of an emitter is not, though it has the emitter's tag"""
    dom = bpy.data.objects.get(ob.get(LIVE_TAG + "_emitter") or "")
    return dom is not None and ob.name in dom.get("emitters", [])


def _fresh_selection(context):
    """Selected meshes that are not part of a live fire yet (Start makes a new fire from them)"""
    return [o for o in context.selected_objects if o.type in EMITTER_TYPES
            and not any(o.get(LIVE_TAG + k) for k in ("", "_baked")) and not _burns(o)]


def _sim_for(domain, context):
    sim = SIMS.get(domain.name)
    if sim is None:  # e.g. after reloading the file: rebuild from the stored emitter list
        sim = new_sim(domain, context.scene.sloppy_fire)
    return sim


class SLOPPYFIRE_OT_live_start(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_start"
    bl_label = "Add Fire"
    bl_description = ("Add a live fire with the preset shown (or, when it is the one in use, with the settings shown). Set the selected meshes on fire with the GPU solver: it runs live in the viewport, no bake. "
                      "With nothing selected: a new emitter that suits the preset, at the 3D cursor")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        src = active_settings(context)          # the settings shown: the scene's (no fire yet) or the active fire's
        picked = src.live_preset if isinstance(src.id_data, bpy.types.Object) and src.live_preset != used_preset(src) else None
        emitters = _fresh_selection(context)
        domain = bpy.data.objects.new("SloppyFire_LiveFire", bpy.data.meshes.new("SloppyFireLive"))
        context.collection.objects.link(domain)
        domain[LIVE_TAG] = True
        domain[OWN_SETTINGS] = True
        s = domain.sloppy_fire                  # the new fire's own settings: a copy of those shown
        copy_settings(src, s)
        if picked is not None:                  # a preset picked (not applied) next to another fire: the new fire gets it,
            show_preset(s, picked)              # the other fire keeps its own
            s.live_preset_used = picked
            _apply_preset_settings(s, picked)   # (no simulation yet: nothing restarts)
            show_preset(src, used_preset(src))
        if not emitters:
            emitters = [_new_emitter(context, s)]
            emitters[0][AUTO_EMITTER] = _emitter_shape(s)       # made by us: a preset may reshape it
        elif any(AUTO_EMITTER not in o for o in emitters):
            _mesh_box(s, used_preset(s))
        domain.name = f"{emitters[0].name}_LiveFire"
        domain["emitters"] = [o.name for o in emitters]
        domain.hide_render = True
        for o in emitters:
            o[LIVE_TAG + "_emitter"] = domain.name
        _preset_forces(context, s, domain)
        new_sim(domain, s, refit=True)
        _ensure_draw_handler()
        bpy.ops.object.select_all(action="DESELECT")
        domain.select_set(True)
        context.view_layer.objects.active = domain
        _PLAYING.add(domain.name)
        if not bpy.app.timers.is_registered(_tick):
            bpy.app.timers.register(_tick)
        sim = SIMS[domain.name]
        self.report({"INFO"}, f"Live fire on the GPU, grid {sim.N[0]} x {sim.N[1]} x {sim.N[2]}")
        return {"FINISHED"}


AUTO_EMITTER = LIVE_TAG + "_auto_emitter"   # on emitters Sloppy Fire made itself: the shape they have


def _emitter_shape(s):
    """The emitter shape the current preset asks for: its own (RING, CLUSTER ..) or its category's"""
    return PRESETS.get(s.live_preset, (0, 0, 0, {}))[3].get("emitter") or s.live_preset_category


def _mesh_box(s, key):
    """The box size on the user's own meshes. Width and Height count in emitter sizes: a preset that makes a tiny emitter in a big box
    (a nozzle, a wick) has a second, smaller size in "mesh_box". A size the user changed stays"""
    over = PRESETS.get(key, (0, 0, 0, {}))[3]
    if "mesh_box" in over and all(abs(getattr(s, k) - over.get(k, BASE[k])) < 1e-4 for k in ("live_width", "live_height")):
        s.live_width, s.live_height = over["mesh_box"]


def _reshape_auto_emitter(context, s, domain):
    """A fire whose only emitter Sloppy Fire made: give it the shape the new preset wants (a ring for the portal ..).
    The user's own emitters are never changed"""
    names = [n for n in domain.get("emitters", []) if n in bpy.data.objects]
    if len(names) != 1:
        return
    ob = bpy.data.objects[names[0]]
    want = _emitter_shape(s)
    if ob.type != "MESH" or AUTO_EMITTER not in ob or ob[AUTO_EMITTER] == want:
        return
    cur = context.scene.cursor.location.copy()
    lift = {"CLOUD": 2.0, "LIQUID": 1.5, "EXPLOSION": 0.4, "JET": 0.15, "MAGIC": 0.25, "FIRE": 0.1, "SMOKE": 0.1,
            "RING": 0.1, "DISC": 0.03, "CLUSTER": 0.35, "PUFFS": 2.0, "SHEET": 2.0, "GROUND_SHEET": 0.1,
            "TIP": 0.3, "BOWL": 0.6, "HALO": 1.0, "RING_UP": 0.85, "ORB": 1.2, "WICK": 0.05, "COALS": 0.08, "CAN": 0.09,
            "NOZZLE": 0.8, "EXHAUST": 0.8, "WALL": 0.2, "PUFF_ROW": 2.0, "TWIN": 2.0, "SPILL": 2.2, "BLOCK": 0.5, "CRATE": 0.3}   # how high _new_emitter puts each shape
    old = lift.get(ob[AUTO_EMITTER], 0.0) * ob.scale.x
    context.scene.cursor.location = ob.location - Vector((0.0, 0.0, old))   # where it was made
    try:
        tmp = _new_emitter(context, s)
    finally:
        context.scene.cursor.location = cur
    old_me = ob.data
    ob.data, ob.location, ob.scale = tmp.data, tmp.location, tmp.scale
    bpy.data.objects.remove(tmp)
    if old_me.users == 0:
        bpy.data.meshes.remove(old_me)
    ob[AUTO_EMITTER] = want


def _emitter_material():
    """One black material for the emitters Sloppy Fire makes: they don't shine through the fire"""
    mat = bpy.data.materials.get("Sloppy Fire Emitter")
    if mat is None:
        mat = bpy.data.materials.new("Sloppy Fire Emitter")
        mat.diffuse_color = (0.02, 0.02, 0.02, 1.0)          # Solid shading
        mat.roughness = 0.8
        mat.use_nodes = True
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.01, 0.01, 0.01, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def _new_emitter(context, s):
    """A simple emitter mesh at the 3D cursor, shaped for the preset's category"""
    ob = _new_emitter_mesh(context, s)
    if ob.type == "MESH" and not ob.data.materials:
        ob.data.materials.append(_emitter_material())
    return ob


def _new_emitter_mesh(context, s):
    import bmesh

    cat = s.live_preset_category
    over = PRESETS.get(used_preset(s), (0, 0, 0, {}))[3]
    if over.get("emitter"):
        ob = _shaped_emitter(context, over["emitter"])
        ob.scale = (over.get("emitter_scale", 1.0),) * 3
        return ob
    name = {"FIRE": "Fire Emitter", "EXPLOSION": "Blast Emitter", "SMOKE": "Smoke Emitter", "JET": "Jet Nozzle", "CLOUD": "Cloud Emitter",
            "LIQUID": "Liquid Spout"}.get(cat, "Emitter")
    bm = bmesh.new()
    if cat == "CLOUD":                                       # a flat blob up in the air
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.6)
        bmesh.ops.scale(bm, vec=(1.4, 1.0, 0.55), verts=bm.verts)
        lift = 2.0
    elif cat == "LIQUID":                                    # a small spout above the ground
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.12)
        lift = 1.5
    elif cat == "EXPLOSION":
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.4)
        lift = 0.4
    elif cat == "JET":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.12, radius2=0.12, depth=0.3)
        lift = 0.15
    elif cat == "MAGIC":
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.25)
        lift = 0.25
    else:                                                    # fire / smoke: a low, round bed
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.4, radius2=0.35, depth=0.2)
        lift = 0.1
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    context.collection.objects.link(ob)
    ob.location = context.scene.cursor.location + Vector((0.0, 0.0, lift))
    return ob


def _shaped_emitter(context, shape):
    """The emitter a preset asks for: RING (a flat torus: portals, fire rings) or DISC (a thin round pad on the ground: tornadoes)"""
    import bmesh
    import random

    def ball(r, c, scale=(1.0, 1.0, 1.0), sub=2):
        verts = bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)["verts"]
        bmesh.ops.scale(bm, vec=scale, verts=verts)
        bmesh.ops.translate(bm, vec=c, verts=verts)

    def box(x, y, z):
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(x, y, z), verts=bm.verts)

    bm = bmesh.new()
    if shape in ("RING", "HALO", "RING_UP"):
        # RING: a flat torus on the ground (portals, fire rings); HALO: the same up in the air; RING_UP: standing upright (a gate)
        name, lift = {"RING": ("Ring Emitter", 0.1), "HALO": ("Halo Emitter", 1.0), "RING_UP": ("Gate Emitter", 0.85)}[shape]
        R, r, nu, nv = 0.7, 0.07, 48, 8

        def co(u, v):
            a, b = u * 2 * math.pi / nu, v * 2 * math.pi / nv
            x, y, z = (R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a), r * math.sin(b)
            return (x, z, y) if shape == "RING_UP" else (x, y, z)
        grid = [[bm.verts.new(co(u, v)) for v in range(nv)] for u in range(nu)]
        for u in range(nu):
            for v in range(nv):
                bm.faces.new((grid[u][v], grid[(u + 1) % nu][v], grid[(u + 1) % nu][(v + 1) % nv], grid[u][(v + 1) % nv]))
    elif shape in ("CLUSTER", "PUFFS"):
        # several balls of different sizes: blasts that go off in several places, clouds made of puffs (flat bottom)
        rng = random.Random(7)
        if shape == "CLUSTER":
            name, lift, n, spread, rr = "Cluster Emitter", 0.35, 6, (0.5, 0.5, 0.2), (0.14, 0.32)
        else:
            name, lift, n, spread, rr = "Cloud Puffs", 2.0, 9, (1.1, 0.55, 0.15), (0.28, 0.55)
        for i in range(n):
            r = rng.uniform(*rr) if i else rr[1]
            c = Vector((0.0, 0.0, 0.0)) if i == 0 else Vector(rng.uniform(-1, 1) * spread[j] for j in range(3))
            if shape == "PUFFS":
                c.z += r * 0.5 - rr[1] * 0.5                       # bottoms near one height
            geom = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r)
            bmesh.ops.translate(bm, vec=c, verts=geom["verts"])
        if shape == "PUFFS":
            floor = -rr[1] * 0.35
            for v in bm.verts:                                     # a flat base, like real cumulus
                v.co.z = max(v.co.z, floor)
    elif shape == "ORB":                                   # a ball floating at about head height: orbs, spells
        name, lift = "Orb Emitter", 1.2
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.2)
    elif shape == "TIP":                                   # a tiny glowing tip: cigarette, incense, a smoking wick (thin wisps)
        name, lift = "Smoke Tip", 0.3
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=0.03)   # ~12 voxels: Solid Emitters can neck the smoke
    elif shape == "BOWL":                                  # a raised round pad: fog that pours over the rim (dry ice)
        name, lift = "Fog Bowl", 0.6
        bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.3, radius2=0.3, depth=0.08)
    elif shape in ("SHEET", "GROUND_SHEET"):                 # a long, thin sheet across the wind: cirrus streaks, a fog bank
        name, lift = ("Cloud Sheet", 2.0) if shape == "SHEET" else ("Fog Sheet", 0.1)
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(2.0, 6.2, 0.19), verts=bm.verts)
    elif shape == "WICK":                                  # a candle's wick
        name, lift = "Wick", 0.05
        ball(0.02, (0.0, 0.0, 0.0), (1.0, 1.0, 2.0))
    elif shape == "COALS":                                 # a round bed of small lumps
        name, lift = "Coals", 0.08
        rng = random.Random(3)
        for i in range(26):
            a, r = i * 2.4, 0.36 * math.sqrt((i + 0.5) / 26)
            ball(rng.uniform(0.05, 0.08), (r * math.cos(a), r * math.sin(a), rng.uniform(-0.02, 0.03)), sub=1)
    elif shape == "CAN":                                   # a smoke grenade standing on the ground
        name, lift = "Smoke Can", 0.09
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.07, radius2=0.07, depth=0.18)
    elif shape in ("NOZZLE", "EXHAUST"):                   # a short pipe that points sideways (+X); EXHAUST: twice the size
        name, lift, r = ("Nozzle", 0.8, 0.05) if shape == "NOZZLE" else ("Exhaust Nozzle", 0.8, 0.1)
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=r, radius2=r, depth=2.0 * r, matrix=Matrix.Rotation(math.pi / 2.0, 4, "Y"))
    elif shape == "TWIN":                                  # the two engines of a jet high up: contrails
        name, lift = "Twin Engines", 2.0
        for y in (-0.3, 0.3):
            ball(0.05, (0.0, y, 0.0))
    elif shape == "PUFF_ROW":                              # a long row of cloud puffs with a flat base
        name, lift = "Cloud Bank", 2.0
        rng = random.Random(5)
        for i in range(15):
            r = rng.uniform(0.28, 0.5)
            ball(r, (rng.uniform(-0.45, 0.45), -2.2 + i * 4.4 / 14, r * 0.5))
        for v in bm.verts:
            v.co.z = max(v.co.z, -0.1)
    elif shape == "WALL":                                  # a long, low bar across the wind: a front of sand
        name, lift = "Sand Front", 0.2
        box(0.4, 6.0, 0.4)
    elif shape == "SPILL":                                 # the edge the water falls from
        name, lift = "Waterfall Edge", 2.2
        box(0.16, 2.2, 0.1)
    elif shape == "CRATE":                                 # a burning box
        name, lift = "Burning Crate", 0.3
        box(0.6, 0.6, 0.6)
    elif shape == "BLOCK":                                 # a tank of water standing on the ground
        name, lift = "Water Block", 0.5
        box(0.8, 1.8, 1.0)
    else:
        name, lift = "Disc Emitter", 0.03
        bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.5, radius2=0.5, depth=0.06)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    context.collection.objects.link(ob)
    ob.location = context.scene.cursor.location + Vector((0.0, 0.0, lift))
    return ob


PRESET_FORCE_TAG = LIVE_TAG + "_preset_force"   # on force objects a preset made: the name of their live domain


def _preset_forces(context, s, domain):
    """Remove the forces the last preset made for this fire, make the ones the current preset lists ("forces": [dict(kind=..)]).
    They sit at the first emitter (sizes and offsets in multiples of its radius) and are parented to it, so they move with it.
    kind: RING / LINE / EDDIES (Sloppy Fire forces) or a Blender field type (VORTEX, FORCE, TURBULENCE, WIND)"""
    for o in [o for o in bpy.data.objects if o.get(PRESET_FORCE_TAG) == domain.name]:
        bpy.data.objects.remove(o)
    specs = PRESETS.get(used_preset(s), (0, 0, 0, {}))[3].get("forces", [])
    em = next((bpy.data.objects[n] for n in domain.get("emitters", []) if n in bpy.data.objects), None)
    if not specs or em is None:
        return
    bb = [em.matrix_world @ Vector(c) for c in em.bound_box]
    lo = Vector([min(c[i] for c in bb) for i in range(3)])
    hi = Vector([max(c[i] for c in bb) for i in range(3)])
    rad = max(hi.x - lo.x, hi.y - lo.y) / 2.0 or 0.5
    base = Vector(((lo.x + hi.x) / 2.0, (lo.y + hi.y) / 2.0, lo.z))
    colls = list(domain.users_collection) or [context.scene.collection]
    for k, sp in enumerate(specs):
        kind = sp["kind"]
        ob = bpy.data.objects.new(f"TF {s.live_preset.title()} {kind.title()}", None)
        for c in colls:
            c.objects.link(ob)
        ob[PRESET_FORCE_TAG] = domain.name
        ob.hide_render = True
        ob.location = base + Vector(sp.get("offset", (0.0, 0.0, 0.0))) * rad
        ob.rotation_euler = sp.get("rotation", (0.0, 0.0, 0.0))
        ob.empty_display_size = sp.get("size", 1.0) * rad
        if sp.get("full_height"):                              # a line up the whole box: from the base to near its top
            top = hi.z + s.live_height * max(hi - lo)            # the room above the emitter the box will get (it may not be sized yet)
            half = max(0.1, (top - base.z) * 0.45)
            ob.location.z = base.z + half
            ob.empty_display_size = half
        if kind in ("RING", "LINE", "EDDIES"):
            ob.empty_display_type = {"LINE": "SINGLE_ARROW", "RING": "CIRCLE"}.get(kind, "CUBE")
            f = ob.sloppy_fire_force
            f.kind = kind
            f.strength, f.flow = sp.get("strength", 4.0), sp.get("flow", 0.0)
            f.radius = sp.get("reach", 0.5) * rad
        else:
            ob.empty_display_type = "PLAIN_AXES"
            with context.temp_override(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
                bpy.ops.object.forcefield_toggle()             # an empty made in code has no field settings until this
            fd = ob.field
            fd.type = kind
            fd.strength, fd.flow = sp.get("strength", 4.0), sp.get("flow", 0.0)
            fd.falloff_type = sp.get("falloff", "SPHERE")
            fd.falloff_power = sp.get("power", 0.0)
            if "max_distance" in sp:
                fd.use_max_distance, fd.distance_max = True, sp["max_distance"] * rad
            if kind == "TURBULENCE":
                fd.size = sp.get("noise_size", 0.5) * rad
            fc = bpy.context.scene.sloppy_fire.live_field_collection
            if fc is not None and ob.name not in fc.objects:
                fc.objects.link(ob)
        ob.parent = em
        ob.matrix_parent_inverse = em.matrix_world.inverted()


class SLOPPYFIRE_OT_live_play(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_play"
    bl_label = "Play / Pause"
    bl_description = ("Run or pause this fire only, the other fires stay as they are. "
                      "To run all fires together, play the timeline")

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        if _sim_for(domain, context) is None:
            return {"CANCELLED"}
        _ensure_draw_handler()
        if domain.name in _PLAYING:
            _PLAYING.discard(domain.name)
            if not _PLAYING and _TL_DRIVE["on"] and _timeline_playing():   # the last fire the timeline was playing: stop it too
                bpy.ops.screen.animation_cancel(restore_frame=False)
        else:
            _PLAYING.add(domain.name)
            if not bpy.app.timers.is_registered(_tick):
                bpy.app.timers.register(_tick)
        return {"FINISHED"}


class SloppyFireForce(bpy.types.PropertyGroup):
    kind: bpy.props.EnumProperty(name="Force", items=[("NONE", "None", ""), ("LINE", "Line Force",
                                                                             "Pushes the flow away from a line (negative: pulls it in), Flow carries it along"),
                                                       ("EDDIES", "Eddies", "Short-lived swirls that drift around inside the box"),
                                                       ("RING", "Ring Force",
                                                        "Rolls the flow around a ring (smoke rings, portals) and spins it around the ring's axis"),
                                                       ("FIELD", "Vector Field", "A .fga vector field, inside the box")], default="NONE")
    strength: bpy.props.FloatProperty(name="Strength", default=4.0, soft_min=-30.0, soft_max=30.0,
                                      description="Line Force: push away (negative pulls in), m/s². Eddies: swirl, m/s². Ring Force: roll around the ring, up "
                                                  "through the middle (negative: down), m/s². Vector Field: scales its velocities")
    radius: bpy.props.FloatProperty(name="Radius", default=1.0, min=0.01, soft_max=10.0, subtype="DISTANCE", unit="LENGTH",
                                    description="Line Force: how far from the line it reaches. Eddies: size of one swirl. Ring Force: how far from the ring it reaches")
    flow: bpy.props.FloatProperty(name="Flow", default=0.0, soft_min=-30.0, soft_max=30.0,
                                  description="Line Force: carry the flow along the line (its arrow). Ring Force: spin the flow around the ring's axis (negative: the other way). m/s²")
    count: bpy.props.IntProperty(name="Most At Once", default=6, min=1, max=16, description="How many eddies there are at the same time")
    life: bpy.props.FloatProperty(name="Life", default=1.5, min=0.1, soft_max=10.0, subtype="TIME_ABSOLUTE", description="Seconds one eddy lasts")
    filepath: bpy.props.StringProperty(name="File", subtype="FILE_PATH", description="The .fga vector field file")
    steer: bpy.props.FloatProperty(name="Steer", default=2.0, min=0.0, soft_max=20.0,
                                   description="How fast the flow turns to the field's velocity (per second). It never gets faster than the field")
    push: bpy.props.FloatProperty(name="Push", default=0.0, min=0.0, soft_max=10.0, description="Keep accelerating the flow along the field (per second)")
    z_fastest: bpy.props.BoolProperty(name="Z Fastest", default=False, description="The file lists Z first: try this if the field looks scrambled")


class SloppyFireEmitter(bpy.types.PropertyGroup):
    """One emitter's own settings. They multiply the fire's settings (and the tf_ Geometry Nodes attributes)"""
    show_expanded: bpy.props.BoolProperty(name="Show Settings", default=False, options=set(), description="Show this emitter's own settings")
    fuel: bpy.props.FloatProperty(name="Fuel", default=1.0, min=0.0, soft_max=4.0,
                                  description="How much fuel this emitter gives off. 1: as the panel says, 0: none")
    smoke: bpy.props.FloatProperty(name="Smoke", default=1.0, min=0.0, soft_max=4.0,
                                   description="How much smoke this emitter gives off. 1: as the panel says, 0: none")
    heat: bpy.props.FloatProperty(name="Heat", default=1.0, min=0.0, soft_max=4.0, description="How hot this emitter's gas is. At 0 its fuel does not ignite")
    particles: bpy.props.FloatProperty(name="Particles", default=1.0, min=0.0, soft_max=4.0,
                                       description="How many sparks or embers this emitter gives off. 1: the particle Rate, 0: none")
    use_frames: bpy.props.BoolProperty(name="Frame Range", default=False, description="This emitter gives off fire only from Start to End")
    frame_start: bpy.props.IntProperty(name="Start", default=1, description="First frame this emitter gives off fire")
    frame_end: bpy.props.IntProperty(name="End", default=50, description="Last frame this emitter gives off fire")


def _draw_emitter_settings(layout, o):
    """The expandable row of one emitter's own settings in the Emitters box"""
    e = o.sloppy_fire_emitter
    col = layout.column(align=True)
    for p in ("fuel", "smoke", "heat", "particles"):
        col.prop(e, p)
    col.prop(e, "use_frames")
    row = col.row(align=True)
    row.active = e.use_frames                                # greyed out while off (still editable, like Blender does)
    row.prop(e, "frame_start")
    row.prop(e, "frame_end")


class SLOPPYFIRE_OT_live_add_force(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_add_force"
    bl_label = "Add Force"
    bl_description = "Add a force object for the live fire at the 3D cursor"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(items=[("LINE", "Line Force", ""), ("EDDIES", "Eddies", ""), ("RING", "Ring Force", ""), ("FIELD", "Vector Field", "")])

    def execute(self, context):
        name = {"LINE": "TF Line Force", "EDDIES": "TF Eddies", "RING": "TF Ring Force", "FIELD": "TF Vector Field"}[self.kind]
        ob = bpy.data.objects.new(name, None)
        ob.empty_display_type = {"LINE": "SINGLE_ARROW", "RING": "CIRCLE"}.get(self.kind, "CUBE")
        ob.empty_display_size = 1.0
        ob.location = context.scene.cursor.location
        context.collection.objects.link(ob)
        f = ob.sloppy_fire_force
        f.kind = self.kind
        if self.kind == "EDDIES":
            f.strength, f.radius = 6.0, 0.5
        elif self.kind == "RING":
            f.strength, f.radius, f.flow = 6.0, 0.5, 0.0
        elif self.kind == "FIELD":
            f.strength = 1.0
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        return {"FINISHED"}


class SLOPPYFIRE_PT_force(bpy.types.Panel):
    bl_label = "Sloppy Fire Force"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "EMPTY" and context.object.sloppy_fire_force.kind != "NONE"

    def draw(self, context):
        _draw_force(self.layout, context.object)


# Blender's own force field objects (Add > Force Field) the live fire follows, -> kind in the shader
BLENDER_FIELDS = {"FORCE": 1, "WIND": 2, "VORTEX": 3, "TURBULENCE": 4, "DRAG": 5}


def _blender_field(o):
    fd = getattr(o, "field", None)
    return fd is not None and fd.type in BLENDER_FIELDS and not o.get(LIVE_TAG)


def _field_objects(scene):
    """The force fields the live fire follows: those in Field Collection, or every one in the scene"""
    coll = scene.sloppy_fire.live_field_collection
    return [o for o in (coll.all_objects if coll else scene.objects) if _blender_field(o)]


def _draw_blender_field(layout, ob):
    fd = ob.field
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    if fd.type == "DRAG":
        col.prop(fd, "linear_drag", text="Linear")
        col.prop(fd, "quadratic_drag", text="Quadratic")
    else:
        col.prop(fd, "strength")
        col.prop(fd, "flow")
        if fd.type == "TURBULENCE":
            col.prop(fd, "size")
            col.prop(fd, "seed")
    col.prop(fd, "falloff_power", text="Falloff Power")
    row = col.row(heading="Max Distance")
    row.prop(fd, "use_max_distance", text="")
    sub = row.row()
    sub.active = fd.use_max_distance
    sub.prop(fd, "distance_max", text="")


def _draw_force(layout, ob):
    f = ob.sloppy_fire_force
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(f, "kind")
    if f.kind == "LINE":
        for p in ("strength", "flow", "radius"):
            col.prop(f, p)
        col.label(text="The line runs along the arrow; its length is the empty's Size x 2", icon="INFO")
    elif f.kind == "EDDIES":
        for p in ("strength", "radius", "count", "life"):
            col.prop(f, p)
    elif f.kind == "RING":
        col.prop(f, "strength", text="Roll")
        col.prop(f, "flow", text="Spin")
        col.prop(f, "radius", text="Reach")
        col.label(text="The ring is the empty's circle: scale the empty to size it", icon="INFO")
    elif f.kind == "FIELD":
        for p in ("filepath", "strength", "steer", "push", "z_fastest"):
            col.prop(f, p)
        if f.filepath and _field_texture(f) is None:
            col.label(text="The file can't be read (see the console)", icon="ERROR")


EMITTER_GROUP = "Sloppy Fire Emitter"


def emitter_group():
    """The 'Sloppy Fire Emitter' Geometry Nodes group: one node that stores every tf_ attribute from its inputs
    (fields: plug noise, Scene Time, a simulation zone... into them). Made once per file"""
    ng = bpy.data.node_groups.get(EMITTER_GROUP)
    if ng is not None and ng.bl_idname == "GeometryNodeTree":
        return ng
    ng = bpy.data.node_groups.new(EMITTER_GROUP, "GeometryNodeTree")
    ng.description = "Stores the attributes Sloppy Fire reads from an emitter: how much fuel, smoke, heat and sparks each point gives off, its gas velocity and smoke colour"
    ng.is_modifier = True
    io = ng.interface
    io.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    io.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    specs = (("Fuel", "NodeSocketFloat", 1.0, "Fuel given off here (1 = the panel's Fuel, 0 = none)"),
             ("Smoke", "NodeSocketFloat", 1.0, "Smoke given off here (1 = the panel's amount)"),
             ("Heat", "NodeSocketFloat", 1.0, "Heat given off here (1 = the panel's amount)"),
             ("Particles", "NodeSocketFloat", 1.0, "Sparks / embers born here (1 = the particle Rate, 0 = none)"),
             ("Use Velocity", "NodeSocketBool", False, "The gas leaves each point with Velocity"),
             ("Velocity", "NodeSocketVector", (0.0, 0.0, 2.0), "Metres per second, in the object's axes"),
             ("Use Color", "NodeSocketBool", False, "The smoke takes Color"),
             ("Color", "NodeSocketColor", (1.0, 0.4, 0.1, 1.0), "Colour of the smoke given off here"),
             ("Particle Life", "NodeSocketFloat", 1.0, "Sparks / embers born here live this many times the particle Life"),
             ("Use Particle Velocity", "NodeSocketBool", False, "Sparks / embers born here start with Particle Velocity"),
             ("Particle Velocity", "NodeSocketVector", (0.0, 0.0, 4.0), "Start speed and direction of the sparks / embers, m/s in the object's axes"))
    for name, typ, dflt, desc in specs:
        it = io.new_socket(name, in_out="INPUT", socket_type=typ)
        it.default_value = dflt
        it.description = desc
        if typ == "NodeSocketFloat":
            it.min_value = 0.0
    N, L = ng.nodes, ng.links
    gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    gin.location, gout.location = (-900, 0), (1900, 0)
    geo = gin.outputs["Geometry"]
    x = -600
    for attr, sock, dtype, switch in (("tf_fuel", "Fuel", "FLOAT", None), ("tf_smoke", "Smoke", "FLOAT", None), ("tf_heat", "Heat", "FLOAT", None),
                                      ("tf_particles", "Particles", "FLOAT", None), ("tf_velocity", "Velocity", "FLOAT_VECTOR", "Use Velocity"),
                                      ("tf_color", "Color", "FLOAT_COLOR", "Use Color"), ("tf_particle_life", "Particle Life", "FLOAT", None),
                                      ("tf_particle_velocity", "Particle Velocity", "FLOAT_VECTOR", "Use Particle Velocity")):
        st = N.new("GeometryNodeStoreNamedAttribute")
        st.location, st.label = (x, 0), attr
        st.data_type, st.domain = dtype, "POINT"
        st.inputs["Name"].default_value = attr
        L.new(geo, st.inputs["Geometry"])
        L.new(gin.outputs[sock], st.inputs["Value"])
        if switch:                                         # stored only when asked: a stored velocity / colour always counts
            sw = N.new("GeometryNodeSwitch")
            sw.input_type = "GEOMETRY"
            sw.location = (x + 180, -220)
            L.new(gin.outputs[switch], sw.inputs["Switch"])
            L.new(geo, sw.inputs["False"])
            L.new(st.outputs["Geometry"], sw.inputs["True"])
            geo = sw.outputs[0]
            x += 360
        else:
            geo = st.outputs["Geometry"]
            x += 200
    L.new(geo, gout.inputs["Geometry"])
    return ng


class SLOPPYFIRE_OT_live_emitter_nodes(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_emitter_nodes"
    bl_label = "Add Emitter Attributes"
    bl_description = ("Add the 'Sloppy Fire Emitter' Geometry Nodes modifier to the selected emitters: fuel, smoke, heat, sparks, velocity "
                      "and colour per point. Plug fields into it, or use it as a node in your own node tree (Add > Group)")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(o.type in ("MESH", "CURVE", "FONT") and not o.get(LIVE_TAG) for o in context.selected_objects)

    def execute(self, context):
        ng = emitter_group()
        n = 0
        for o in context.selected_objects:
            if o.type not in ("MESH", "CURVE", "FONT") or o.get(LIVE_TAG):
                continue
            if any(m.type == "NODES" and m.node_group == ng for m in o.modifiers):
                continue
            o.modifiers.new(EMITTER_GROUP, "NODES").node_group = ng
            n += 1
        self.report({"INFO"}, "Added to %d object(s)" % n)
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_add_field(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_add_field"
    bl_label = "Add Force Field"
    bl_description = "Add one of Blender's force fields in the middle of the fire's box. The live fire follows Wind, Vortex, Force, Turbulence and Drag fields"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(items=[(k, k.title(), "") for k in BLENDER_FIELDS])

    def execute(self, context):
        domain = find_live_domain(context)
        loc = domain.matrix_world @ (sum((Vector(c) for c in domain.bound_box), Vector()) / 8.0) if domain else context.scene.cursor.location
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.effector_add(type=self.kind, location=loc)
        ob = context.active_object
        if self.kind == "WIND":                                 # blow sideways (+X), not up into the fire
            ob.rotation_euler = (0.0, math.radians(90.0), 0.0)
            ob.field.strength = 4.0
        elif self.kind == "VORTEX":
            ob.field.strength = 6.0
        elif self.kind == "TURBULENCE":
            ob.field.strength, ob.field.size = 6.0, 0.5
        elif self.kind == "DRAG":
            ob.field.linear_drag = 1.0
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_step(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_step"
    bl_label = "Step"
    bl_description = "Pause and advance the live simulation by one frame, to look at it closely"

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        sim = _sim_for(domain, context)
        if sim is None:
            return {"CANCELLED"}
        _PLAYING.discard(domain.name)
        _ensure_draw_handler()
        s = fire_settings(domain)
        _advance_timeline(context.scene, s, 1.0 / 24.0 * s.live_speed)
        for _ in range(s.live_substeps):
            sim.step(s, 1.0 / 24.0 * s.live_speed / s.live_substeps)
        _redraw()
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_render_sun(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_render_sun"
    bl_label = "Add Render Sun"
    bl_description = ("Add a Sun lamp along the viewport key light (Light Direction), as strong as the viewport shows it: "
                      "renders of the bake are then lit like the viewport. Click again after changing the key light")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = active_settings(context)
        ob = bpy.data.objects.get("SloppyFire Sun")
        if ob is None or ob.type != "LIGHT":
            ob = bpy.data.objects.new("SloppyFire Sun", bpy.data.lights.new("SloppyFire Sun", "SUN"))
            context.scene.collection.objects.link(ob)
        d = Vector(s.live_light_dir).normalized()
        ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()        # a Sun shines along its -Z: +Z points at the light
        ob.data.energy = (1.0 - s.live_ambient) / (LIGHT_NORM * max(s.live_scene_gain, 1e-3))   # the viewport stays as it was
        ob.data.angle = 0.1
        for dom in (o for o in context.scene.objects if o.get(LIVE_TAG)):
            ob.location = dom.matrix_world.translation + d * 6.0
            break
        self.report({"INFO"}, f"{ob.name}: strength {ob.data.energy:.2f}")
        _redraw()
        return {"FINISHED"}


_BOX_GIZMO_COLORS = ((1.0, 0.2, 0.1), (1.0, 0.2, 0.1), (0.2, 1.0, 0.1), (0.2, 1.0, 0.1), (0.2, 0.1, 1.0), (0.2, 0.1, 1.0))


class SLOPPYFIRE_GGT_domain_box(bpy.types.GizmoGroup):
    """Six handles on the faces of the selected live domain's box: drag one to move that side"""
    bl_idname = "SLOPPYFIRE_GGT_domain_box"
    bl_label = "Sloppy Fire Domain Box"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT", "SCALE"}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (ob is not None and ob.get(LIVE_TAG) and ob.type == "MESH" and ob.mode == "OBJECT" and ob.select_get()
                and context.scene.sloppy_fire.live_box_gizmo and len(ob.data.vertices) > 0)

    def setup(self, context):
        self.handles = []
        for i, col in enumerate(_BOX_GIZMO_COLORS):
            gz = self.gizmos.new("GIZMO_GT_arrow_3d")
            gz.target_set_handler("offset", get=lambda: 0.0, set=lambda v, i=i: self._drag(i, v))
            gz.draw_style = "CROSS"
            gz.use_draw_value = True
            gz.color, gz.alpha = col, 0.9
            gz.color_highlight, gz.alpha_highlight = (1.0, 1.0, 1.0), 1.0
            gz.scale_basis = 0.4
            self.handles.append(gz)
        self.start = None

    def invoke_prepare(self, context, gizmo):
        ob = context.active_object
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        self.start = (ob.name, co.reshape(-1, 3))

    def _drag(self, i, value):
        """Move the box side i (-x, +x, -y, +y, -z, +z) out by value (world units) from where the drag started"""
        ob = bpy.context.active_object
        if ob is None or self.start is None or self.start[0] != ob.name:
            return
        co = self.start[1].copy()
        axis, sign = i // 2, (-1.0 if i % 2 == 0 else 1.0)
        lo, hi = co[:, axis].min(), co[:, axis].max()
        span = max(hi - lo, 1e-6)
        d = value / max(ob.matrix_world.to_scale()[axis], 1e-6)       # world -> the mesh's units
        low, high = co[:, axis] < lo + span * 1e-3, co[:, axis] > hi - span * 1e-3
        if axis < 2 and bpy.context.scene.sloppy_fire.live_box_symmetric:   # X, Y: both sides move, the centre stays
            d = max(d, -span * 0.475)                               # keep at least a sliver of the box
            co[low, axis], co[high, axis] = lo - d, hi + d
        elif sign < 0:
            co[low, axis] = min(lo - d, hi - span * 0.05)
        else:
            co[high, axis] = max(hi + d, lo + span * 0.05)
        ob.data.vertices.foreach_set("co", co.ravel())
        ob.data.update()
        _BOX_GIZMO_USED[0] = True

    def draw_prepare(self, context):
        ob = context.active_object
        if ob is None or not self.handles:
            return
        bb = [Vector(c) for c in ob.bound_box]
        lo = Vector((min(c.x for c in bb), min(c.y for c in bb), min(c.z for c in bb)))
        hi = Vector((max(c.x for c in bb), max(c.y for c in bb), max(c.z for c in bb)))
        mid = (lo + hi) * 0.5
        mw = ob.matrix_world
        rot = mw.to_quaternion().to_matrix()
        for i, gz in enumerate(self.handles):
            axis, sign = i // 2, (-1.0 if i % 2 == 0 else 1.0)
            p = mid.copy()
            p[axis] = lo[axis] if sign < 0 else hi[axis]
            n = Vector((0.0, 0.0, 0.0))
            n[axis] = sign
            z = (rot @ n).normalized()                              # the arrow points out of the face
            y = z.orthogonal().normalized()
            m = Matrix.Identity(4)
            m.col[0].xyz, m.col[1].xyz, m.col[2].xyz, m.col[3].xyz = z.cross(y) * -1.0, y, z, mw @ p
            gz.matrix_basis = m


class SLOPPYFIRE_OT_live_fit_box(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_fit_box"
    bl_label = "Fit Box To Emitters"
    bl_description = "Size the box from the emitters again (Domain Width / Height) and restart. Edit the box in Edit Mode to size it by hand"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        domain.pop(LIVE_TAG + "_manual_box", None)
        new_sim(domain, context.scene.sloppy_fire, refit=True)
        _ensure_draw_handler()
        _redraw()
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_measure_density(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_measure_density"
    bl_label = "Measure Density Range"
    bl_description = ("Set Density Range from the smoke as it is now: the density that 98% of the smoke stays below. "
                      "Run the fire until the smoke looks typical, then click")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        dom = find_live_domain(context)
        return dom is not None and dom.name in SIMS

    def execute(self, context):
        sim = SIMS[find_live_domain(context).name]
        d = sim.read_scalars()[..., 0]
        top = float(d.max())
        smoke = d[d > max(top * 0.02, 1e-5)]               # the smoke itself, not the empty air around it
        if top <= 1e-5 or smoke.size < 64:
            self.report({"WARNING"}, "No smoke yet: play the fire for a moment, then measure")
            return {"CANCELLED"}
        v = round(min(max(float(np.percentile(smoke, 98)), 0.005), 4.0), 3)
        fire_settings(find_live_domain(context)).live_smoke_ramp_end = v
        self.report({"INFO"}, f"Density Range {v} (densest smoke: {top:.3f})")
        _redraw()
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_reset(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_reset"
    bl_label = "Restart"
    bl_description = ("Clear this fire's simulation and start from nothing (also applies a new resolution, domain size and colliders). "
                      "The other fires stay as they are: to restart all, go to the first frame of the timeline")

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        # simulation zones start again with the fire. Not while the timeline plays other fires too: that would restart them all
        if context.scene.sloppy_fire.live_play_timeline and not (_TL_DRIVE["on"] and _PLAYING - {domain.name}):
            _TIMELINE_T[0] = 0.0
            _own_frame_set(context.scene, context.scene.frame_start)
        new_sim(domain, context.scene.sloppy_fire, refit=True)
        _ensure_draw_handler()
        _redraw()
        return {"FINISHED"}


# ---- fires and their emitters: deleted, renamed, duplicated
_EMITTERS = {}        # domain name -> {emitter name: its session_uid}. Kept after a fire is gone: undo and redo can bring it back
_LINKS_N = [0]        # how many objects there were at the last look


def _track_emitters(domain):
    """Remember which objects the fire's emitters are, so a renamed emitter is not taken for a deleted one"""
    old = _EMITTERS.get(domain.name, {})
    _EMITTERS[domain.name] = {n: bpy.data.objects[n].session_uid if n in bpy.data.objects else old.get(n)
                              for n in domain.get("emitters", [])}


def _in_scene(ob):
    return ob is not None and bool(ob.users_scene)


def _emitter_gone():
    """True when an emitter of a fire is not there under its name: deleted or renamed"""
    return any(not _in_scene(bpy.data.objects.get(n)) for dom, ems in _EMITTERS.items() if dom in bpy.data.objects for n in ems)


def _links_soon():
    if not bpy.app.timers.is_registered(_links_check):
        bpy.app.timers.register(_links_check, first_interval=0.02)     # not inside the depsgraph update: objects can't be removed there


@bpy.app.handlers.persistent
def _undo_links(*_args):
    _links_soon()


def _busy():
    """A transform (also the move after Duplicate), a bake or a render is running: don't add or remove objects now"""
    return (bpy.app.is_job_running("RENDER")
            or any(op.bl_idname.startswith(("TRANSFORM_OT_", "OBJECT_OT_duplicate", "SLOPPYFIRE_OT_live_bake", "SLOPPYFIRE_OT_sprite"))
                   for w in bpy.context.window_manager.windows for op in w.modal_operators))


def _links_check():
    """Keep fires and emitters together: a fire whose emitters were all deleted goes too, a renamed emitter stays its emitter,
    and a fire duplicated together with its emitter burns from the copy"""
    try:
        if _busy():
            return 0.2
        for dom in [o for o in bpy.context.scene.objects if o.get(LIVE_TAG)]:
            if dom.name not in _EMITTERS:
                _adopt_duplicate(dom)
                _track_emitters(dom)
                continue
            ems, keep = _EMITTERS[dom.name], []
            for n in dom.get("emitters", []):
                ob, uid = bpy.data.objects.get(n), ems.get(n)
                if not _in_scene(ob) and uid is not None:
                    ob = next((o for o in bpy.data.objects if o.session_uid == uid and _in_scene(o)), None)
                    if ob is not None:                             # renamed
                        keep.append(ob.name)
                    continue
                keep.append(n)
            if keep == list(dom.get("emitters", [])) == list(ems):
                continue
            if keep:
                if keep != list(dom["emitters"]):
                    dom["emitters"] = keep
                _track_emitters(dom)
                sim = SIMS.get(dom.name)
                if isinstance(sim, LiveSim):
                    if len(sim.emitter_names) == len(keep):        # renamed (or that undone): the fire burns on
                        sim.emitter_names = keep
                    else:                                          # one of several deleted (or that undone): start with those there are
                        new_sim(dom, None)
            elif not any(v.get(LIVE_TAG + "_baked") == dom.name for v in _baked_volumes(bpy.context.scene)):
                _remove_fire(dom)                                  # (a baked fire stays: its box holds the look of the bake)
        _redraw()
    except Exception as e:                                         # never let a timer raise
        print("Sloppy Fire: checking the emitters failed:", e)
    return None


def _adopt_duplicate(dom):
    """dom is new here. A copy of a fire's box made together with its emitter: the copied emitter becomes this fire's own"""
    names = dom.get("emitters", [])
    src = next((bpy.data.objects[d] for n in names if n in bpy.data.objects
                and (d := bpy.data.objects[n].get(LIVE_TAG + "_emitter") or "") in bpy.data.objects and d != dom.name), None)
    if src is None or not src.get(LIVE_TAG):
        return
    s = dom.sloppy_fire
    if s.live_ramps is not None and s.live_ramps == src.sloppy_fire.live_ramps:   # its own colour ramps
        s.live_ramps = s.live_ramps.copy()
        s.live_ramps.use_fake_user = True
    copies = [o for o in bpy.context.scene.objects if o.get(LIVE_TAG + "_emitter") == src.name and not _burns(o)]
    if not copies:
        return
    dom["emitters"] = [o.name for o in copies]
    for o in copies:
        o[LIVE_TAG + "_emitter"] = dom.name
    forces = [o for o in bpy.data.objects if o.get(PRESET_FORCE_TAG) == src.name and o.parent in copies]
    for o in forces:
        o[PRESET_FORCE_TAG] = dom.name
    if not forces:
        _preset_forces(bpy.context, s, dom)
    if src.name in SIMS:                                           # shown like the original: a fire that burns if that one does
        new_sim(dom, None)
        if src.name in _PLAYING:
            _PLAYING.add(dom.name)


def _remove_fire(domain):
    """Delete a fire: its simulation, box, preview and the forces its preset made"""
    name = domain.name
    _PLAYING.discard(name)
    sim = SIMS.pop(name, None)
    if sim:
        sim.free()
    for o in bpy.data.objects:
        if o.get(LIVE_TAG + "_emitter") == name:
            del o[LIVE_TAG + "_emitter"]
    for o in [o for o in bpy.data.objects if o.get(PRESET_FORCE_TAG) == name]:
        bpy.data.objects.remove(o)
    remove_preview(name)
    mesh = domain.data
    bpy.data.objects.remove(domain)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
    _redraw()


class SLOPPYFIRE_OT_live_remove(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_remove"
    bl_label = "Remove Live Fire"
    bl_description = "Stop the live simulation and delete its domain"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        _remove_fire(find_live_domain(context))
        return {"FINISHED"}



# ---------------------------------------------------------------- bake to OpenVDB (renders in Cycles and EEVEE)
def _edge_fade(n, e, b=0.0):
    """(nz, ny, nx) weights of the Edge Fade (sides and top) and the Bottom Fade (floor): 1 inside, 0 at the box (as the viewport
    draws it)"""
    if e <= 0.0 and b <= 0.0:
        return None
    x, y, z = ((np.arange(k, dtype=np.float32) + 0.5) / k for k in n)
    smooth = lambda t: t * t * (3.0 - 2.0 * t)  # noqa: E731
    w = np.ones((len(z), len(y), len(x)), np.float32)
    if e > 0.0:
        side = lambda a: np.minimum(a, 1.0 - a)  # noqa: E731
        d = np.minimum(np.minimum(side(x)[None, None, :], side(y)[None, :, None]), (1.0 - z)[:, None, None])
        w = w * smooth(np.clip(d / e, 0.0, 1.0))
    if b > 0.0:
        w = w * (smooth(np.clip(z / b, 0.0, 1.0)) ** 2)[:, None, None]      # squared: clearer at the floor, the middle stays
    return w


def _write_vdb(path, arr, voxel, fire_light=None, velocity=None, dye=None, offset=(0, 0, 0)):
    """arr (nz, ny, nx, 4): density, temperature, fuel, flame -> one .vdb with the grids Principled Volume / the fire material read.
    fire_light (nz, ny, nx): the inner glow, written as the grid 'fire_light'.
    velocity (nz, ny, nx, 3): metres per second in the volume object's space, the grid 'velocity' (motion blur)"""
    import openvdb as vdb

    m = [[voxel.x, 0, 0, 0], [0, voxel.y, 0, 0], [0, 0, voxel.z, 0],
         [offset[0] * voxel.x, offset[1] * voxel.y, offset[2] * voxel.z, 1]]     # follow domain: where the box is this frame
    grids = []
    chans = [("density", arr[..., 0]), ("temperature", arr[..., 1]), ("flame", arr[..., 3])]
    if fire_light is not None:
        chans.append(("fire_light", fire_light))
    for name, a in chans:
        g = vdb.FloatGrid()
        g.copyFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)), (0, 0, 0), 1e-3)  # numpy is z, y, x; VDB is x, y, z
        g.name = name
        g.transform = vdb.createLinearTransform(m)
        grids.append(g)
    if dye is not None:                                 # coloured smoke: 'dye' colour and 'dye_weight' (how much of it)
        wgt = np.clip(dye[..., 3], 0.0, 1.0)
        col = dye[..., :3] / np.maximum(dye[..., 3:4], 1e-4)
        col[wgt < 1e-3] = 0.0
        for name, a, G, tol in (("dye", col, vdb.Vec3SGrid, (1e-3,) * 3), ("dye_weight", wgt, vdb.FloatGrid, 1e-3)):
            g = G()
            g.copyFromArray(np.ascontiguousarray(a.transpose(2, 1, 0, 3) if a.ndim == 4 else a.transpose(2, 1, 0)), (0, 0, 0), tol)
            g.name = name
            g.transform = vdb.createLinearTransform(m)
            grids.append(g)
    if velocity is not None:
        g = vdb.Vec3SGrid()
        g.copyFromArray(np.ascontiguousarray(velocity.transpose(2, 1, 0, 3)), (0, 0, 0), (1e-4, 1e-4, 1e-4))
        g.name = "velocity"
        g.transform = vdb.createLinearTransform(m)
        grids.append(g)
    vdb.write(path, grids=grids)


def _bake_range(scene, domain=None):
    """(first, last) frame the bake writes: the scene's frame range, or the fire's Custom Range (never before the scene's
    first frame, where the fire starts)"""
    s = fire_settings(domain)
    if not s.live_bake_range:
        return scene.frame_start, scene.frame_end
    r0 = max(s.live_bake_start, scene.frame_start)
    return r0, max(s.live_bake_end, r0)


def _mkey(m):
    return [round(v, 5) for r in m for v in r]


RESUME_FILE = "resume.json"     # the checkpoint of a cancelled bake: this (settings, frames) + resume_<tag>.npz (the grids)
_RESUME_CACHE = {}              # path -> (file time, its contents): the panel asks on every redraw


def _remove_resume(folder):
    for f in os.listdir(folder) if os.path.isdir(folder) else ():
        if f == RESUME_FILE or (f.startswith("resume_") and (f.endswith(".npz") or f.endswith(".tmp"))):
            os.remove(os.path.join(folder, f))


def _resume_info(context, domain):
    """The checkpoint of this fire's cancelled bake when Resume can go on from it with the current settings, else None"""
    import json
    folder = os.path.join(_cache_dir(domain.name), "vdb")
    path = os.path.join(folder, RESUME_FILE)
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    hit = _RESUME_CACHE.get(path)
    if hit is None or hit[0] != mt:
        try:
            with open(path) as f:
                hit = _RESUME_CACHE[path] = (mt, json.load(f))
        except (OSError, ValueError):
            return None
    info = hit[1]
    s = fire_settings(domain)
    if (info.get("hash") != _sim_hash(context, domain) or info.get("f0") != context.scene.frame_start or info.get("box") != list(_box_key(domain))
            or info.get("follow") != bool(s.live_follow) or not os.path.exists(os.path.join(folder, info.get("file", ""))) or
            (not s.live_follow and info.get("matrix0") != _mkey(domain.matrix_world))):   # (Follow Emitters: the bake fits the box again)
        return None
    return info


class SLOPPYFIRE_OT_live_bake(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_bake"
    bl_label = "Bake to VDB"
    bl_description = ("Simulate the scene frame range on the GPU and save it as OpenVDB files next to the .blend: "
                      "a Volume object that renders in Cycles and EEVEE. Esc cancels, and Resume can go on from there later")
    bl_options = {"REGISTER"}

    resume: bpy.props.BoolProperty(name="Resume", default=False, options={"HIDDEN", "SKIP_SAVE"},
                                   description="Go on with the cancelled bake from the frame where it stopped")

    @classmethod
    def description(cls, context, props):
        if props.resume:
            return ("Go on with the cancelled bake from the frame where it stopped. "
                    "The new files join the ones already written: one bake, as if it never stopped")
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def invoke(self, context, event):

        scene = context.scene
        self.domain = find_live_domain(context)
        self.s = fire_settings(self.domain)
        info = _resume_info(context, self.domain) if self.resume else None
        if self.resume and info is None:
            self.report({"ERROR"}, "No cancelled bake to go on with, or settings changed since: bake again")
            return {"CANCELLED"}
        _PLAYING.discard(self.domain.name)
        self.frame_before = scene.frame_current
        self.matrix_before = self.domain.matrix_world.copy()   # Follow Emitters moves the box during the bake: put it back after
        if self.s.live_follow:                     # the box moved with the emitters: put it back around them at the first frame
            _own_frame_set(scene, scene.frame_start)
        self.sim = new_sim(self.domain, self.s, refit=self.s.live_follow)
        self.dom_matrix0 = self.domain.matrix_world.copy() if self.sim else None   # follow domain: the box moves during the bake
        if self.sim is None:
            _own_frame_set(scene, self.frame_before)
            self.report({"ERROR"}, "The emitters of this fire are gone")
            return {"CANCELLED"}
        self.folder = os.path.join(_cache_dir(self.domain.name), "vdb")
        os.makedirs(self.folder, exist_ok=True)
        if info is not None:
            err = self._restore(info)
            if err:
                _own_frame_set(scene, self.frame_before)
                self.domain.matrix_world = self.matrix_before
                SIMS.pop(self.domain.name, None)
                self.report({"ERROR"}, err)
                return {"CANCELLED"}
        else:
            _remove_resume(self.folder)            # a new bake: the old checkpoint can't go on with these files
            for f in os.listdir(self.folder):      # only our own frames
                if (f.startswith("fire_") and f.endswith(".vdb")) or (f.startswith("sparks") and f.endswith(".ply")) or f.startswith("loop_"):
                    os.remove(os.path.join(self.folder, f))
            # new file names for every bake: Blender caches volume / PLY files by path and would keep showing an older bake
            self.tag = f"{int(time.time() * 10) % 10 ** 8:08d}"
            self.dyed = False
            self.f0 = scene.frame_start            # the fire always starts here
            self.r0, self.r1 = _bake_range(scene, self.domain)  # the frames written (Custom Range: the frames before r0 only simulate)
            self.frame = self.f0
            self.last_vdb = None
            # Seamless Loop: the first frames are kept (half floats, next to the VDBs), then the fire runs on past the end and
            # those extra frames are blended into the first ones
            self.loop = min(self.s.live_loop_blend, (self.r1 - self.r0 + 1) // 2) if self.s.live_loop and not self.s.live_follow else 0
            self.dt = self.s.live_speed / (scene.render.fps / scene.render.fps_base)
        wm = context.window_manager
        wm.progress_begin(0, self.r1 - self.f0 + 1 + self.loop)
        self.timer = wm.event_timer_add(0.001, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _restore(self, info):
        """Resume: the bake's own state and the simulation's from the checkpoint. -> an error message, or None"""
        if list(self.sim.N) != info["N"] or _mkey(self.domain.matrix_world) != info["matrix0"]:
            return "The fire's box changed since the bake stopped: bake again"
        try:
            with np.load(os.path.join(self.folder, info["file"])) as z:
                arrays = {k: z[k] for k in z.files}
            self.sim.load_state(arrays, info["sim"])
        except (OSError, ValueError, KeyError) as e:
            return f"Could not read the checkpoint ({e}): bake again"
        for k in ("tag", "f0", "r0", "r1", "loop", "frame", "dt", "dyed"):
            setattr(self, k, info[k])
        self.last_vdb = os.path.join(self.folder, info["last_vdb"]) if info["last_vdb"] else None
        if info["follow"]:
            self.domain.matrix_world = Matrix(info["matrix"])     # Follow Emitters: where the box had moved to
        return None

    def _save_resume(self, context):
        """Esc: keep what Resume needs to go on exactly from this frame, next to the VDB files"""
        import json
        arrays, sim_info = self.sim.save_state()
        name = f"resume_{self.tag}.npz"
        with open(os.path.join(self.folder, name + ".tmp"), "wb") as f:   # (compressed: the empty air takes no space)
            np.savez_compressed(f, **arrays)
        os.replace(os.path.join(self.folder, name + ".tmp"), os.path.join(self.folder, name))
        info = dict(hash=_sim_hash(context, self.domain), file=name, tag=self.tag, f0=self.f0, r0=self.r0, r1=self.r1, loop=self.loop,
                    frame=self.frame, dt=self.dt, dyed=self.dyed, last_vdb=os.path.basename(self.last_vdb) if self.last_vdb else None,
                    N=list(self.sim.N), box=list(_box_key(self.domain)), follow=bool(self.s.live_follow), matrix0=_mkey(self.dom_matrix0),
                    matrix=[list(r) for r in self.domain.matrix_world], sim=sim_info)
        path = os.path.join(self.folder, RESUME_FILE)
        with open(path + ".tmp", "w") as f:
            json.dump(info, f)
        os.replace(path + ".tmp", path)

    def modal(self, context, event):
        if event.type == "ESC":
            return self._finish(context, cancelled=True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        scene = context.scene
        extra = self.frame - self.r1 - 1               # >= 0: Seamless Loop, the frames past the end
        out = self.r0 + extra if extra >= 0 else self.frame   # the frame this one is written as
        _own_frame_set(scene, out)                  # animated emitters follow the timeline (past the end: from the start again)
        for _ in range(self.s.live_substeps):
            self.sim.step(self.s, self.dt / self.s.live_substeps)
        if self.frame < self.r0:                    # Custom Range: before its start the fire only burns, nothing is written
            return self._next(context)
        path = os.path.join(self.folder, f"fire_{self.tag}_{out:04d}.vdb")
        early = self.frame - self.r0 < self.loop       # kept for the loop: always written
        if extra < 0 and not early and (self.frame - self.r0) % max(1, self.s.live_bake_step) and self.last_vdb:
            try:                                    # Frame Step: hold the last written frame (a hard link uses no space)
                os.link(self.last_vdb, path)
            except OSError:
                import shutil
                shutil.copyfile(self.last_vdb, path)
            return self._next(context)
        glow = read_fire_light(self.sim, _box(self.domain, self.sim), self.s) if self.s.live_glow else None
        arr = self.sim.read_scalars()
        fade = _edge_fade(self.sim.N, self.s.live_edge_fade, self.s.live_bottom_fade)
        if fade is not None:
            arr = arr * fade[..., None]
            glow = glow * fade if glow is not None else None
        vs = self.sim.voxel_size()
        vel = self.sim.read_velocity() * np.array((vs.x, vs.y, vs.z), np.float32) * self.s.live_speed   # voxels/sim s -> m/s
        vel[(arr[..., 0] + arr[..., 3]) < 1e-3] = 0.0                    # only where there is smoke or fire: small files
        dye = self.sim.read_dye()
        if dye is not None:
            self.dyed = True
            dye = dye * fade[..., None] if fade is not None else dye
        keep = os.path.join(self.folder, f"loop_{self.tag}_{(extra if extra >= 0 else self.frame - self.r0):04d}.npz")
        if extra < 0 and early:
            np.savez(keep, arr=arr.astype(np.float16), vel=vel.astype(np.float16),
                     **({"glow": glow.astype(np.float16)} if glow is not None else {}), **({"dye": dye.astype(np.float16)} if dye is not None else {}))
        elif extra >= 0:                            # blend into the kept start: 0 = all the run-on (it follows the last frame), 1 = the start
            k = np.load(keep)
            t = (extra + 1) / (self.loop + 1)
            t = t * t * (3.0 - 2.0 * t)
            mix = lambda a, b: (a * (1.0 - t) + b.astype(np.float32) * t).astype(np.float32)
            arr, vel = mix(arr, k["arr"]), mix(vel, k["vel"])
            glow = mix(glow, k["glow"]) if glow is not None and "glow" in k else glow
            dye = mix(dye, k["dye"]) if dye is not None and "dye" in k else dye
            k.close()
            os.remove(keep)
            if os.path.exists(path):
                os.remove(path)                     # (may be a Frame Step link to another frame)
        _write_vdb(path, arr, vs, glow, vel, dye, self.sim.shift)
        self.last_vdb = path
        return self._next(context)

    def _next(self, context):
        if self.r0 <= self.frame <= self.r1:        # (past the end, Seamless Loop: the particles of the start stay as they are)
            for slot, _ps in particle_systems(self.s):
                _write_ply(os.path.join(self.folder, f"sparks{slot or ''}_{self.tag}_{self.frame}.ply"), *self.sim.read_particles(slot))
        context.window_manager.progress_update(self.frame - self.f0)
        if self.frame < self.r0:
            txt = f"running up to the first frame {self.frame} / {self.r0}"
        elif self.frame <= self.r1:
            txt = f"baking frame {self.frame} / {self.r1}"
        else:
            txt = f"blending the loop {self.frame - self.r1} / {self.loop}"
        context.area.header_text_set(f"Sloppy Fire: {txt}   (Esc cancels)") if context.area else None
        _redraw()
        self.frame += 1
        if self.frame > self.r1 + self.loop:
            return self._finish(context)
        return {"RUNNING_MODAL"}

    def _finish(self, context, cancelled=False):
        wm = context.window_manager
        wm.event_timer_remove(self.timer)
        wm.progress_end()
        if context.area:
            context.area.header_text_set(None)
        _own_frame_set(context.scene, self.frame_before)
        saved = False
        if cancelled and self.frame > self.f0:      # (before the box goes back: Follow Emitters goes on from where it is now)
            try:
                self._save_resume(context)
                saved = True
            except (OSError, ValueError) as e:
                self.report({"WARNING"}, f"Could not save the bake to resume it later: {e}")
        if not saved:
            _remove_resume(self.folder)
        if self.s.live_follow:
            self.domain.matrix_world = self.matrix_before
            SIMS.pop(self.domain.name, None)
        done = min(self.frame, self.r1 + 1) - self.r0
        if not saved:                               # loop frames not used (cancelled); a checkpoint still needs them
            for f in os.listdir(self.folder):
                if f.startswith(f"loop_{self.tag}_"):
                    os.remove(os.path.join(self.folder, f))
        if done <= 0:
            if saved:
                self.report({"INFO"}, "Cancelled before the first frame of the bake: Resume goes on from here")
            return {"CANCELLED"}
        remove_preview(self.domain.name)            # the baked volume takes over
        vol = _baked_volume(self.domain, self.sim, os.path.join(self.folder, f"fire_{self.tag}_{self.r0:04d}.vdb"), self.r0, done, self.s,
                            self.dyed, self.dom_matrix0)
        for slot, ps in particle_systems(self.s):
            _sparks_object(self.domain, self.folder, ps, self.tag, slot)
        vol[LIVE_TAG + "_hash"] = _sim_hash(context, self.domain)
        copy_settings(self.s, vol.sloppy_fire)      # the bake keeps a copy of its fire's settings (drawn with them if the fire is removed)
        vol[OWN_SETTINGS] = True
        SIMS.pop(self.domain.name, None)            # the baked volume takes over; Play shows the live preview again
        self.domain.hide_set(True)
        if context.scene.sloppy_fire.live_show_bake:
            vol.hide_set(True)                      # baked playback draws it with the live renderer
        _ensure_draw_handler()
        _redraw()
        msg = f"baked {done} frames into {vol.name}" + (" (Resume goes on from here)" if saved else "")
        self.report({"WARNING" if cancelled else "INFO"}, f"{'Cancelled: ' if cancelled else ''}{msg}")
        return {"FINISHED"}


def _write_ply(path, pos, heat, ids=None):
    """Binary PLY point cloud: x, y, z, a 'heat' attribute (1 = just born, 0 = burnt out) and 'pid' (the particle, steady over frames)"""
    if len(pos) == 0:                      # an empty file confuses importers: one invisible point
        pos, heat, ids = np.zeros((1, 3), np.float32), np.zeros(1, np.float32), np.zeros(1, np.float32)
    if ids is None:
        ids = np.arange(len(pos), dtype=np.float32)
    data = np.concatenate([pos.astype(np.float32), heat.astype(np.float32)[:, None], ids.astype(np.float32)[:, None]], axis=1)
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty float heat\nproperty float pid\nend_header\n".encode())
        f.write(data.tobytes())


def _sparks_object(domain, folder, s, tag, slot=0):
    """An object whose Geometry Nodes load sparks<slot>_<tag>_<frame>.ply of the current frame: renders in Cycles and EEVEE.
    s: the particle system's settings (the scene settings for the main one)"""
    kind = {"SPARKS": "Sparks", "EMBERS": "Embers", "ASH": "Ash", "DEBRIS": "Debris"}.get(s.live_particles, "Sparks")
    name = domain.name.replace("_LiveFire", "") + "_" + kind + (f" {slot + 1}" if slot else "")
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        for col in domain.users_collection:
            col.objects.link(ob)
    ob[LIVE_TAG + "_baked"] = domain.name
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    t = N("GeometryNodeInputSceneTime")
    num = N("FunctionNodeFloatToInt")
    L(t.outputs["Frame"], num.inputs[0])
    fmt = N("FunctionNodeFormatString")          # (String Join drops parts of the path here; Format String works)
    fmt.inputs["Format"].default_value = os.path.join(bpy.path.abspath(folder), f"sparks{slot or ''}_{tag}_" + "{frame}.ply")
    fmt.format_items.new("INT", "frame")
    L(num.outputs[0], fmt.inputs["frame"])
    imp = N("GeometryNodeImportPLY")
    L(fmt.outputs[0], imp.inputs["Path"])
    pts = N("GeometryNodeMeshToPoints")
    pts.inputs["Radius"].default_value = s.live_particle_size
    L(imp.outputs[0], pts.inputs["Mesh"])
    if s.live_particle_size_end != 1.0 or s.live_particle_size_random > 0.0:   # radius x mix(Size At End, 1, heat) x random
        hn = N("GeometryNodeInputNamedAttribute"); hn.data_type = "FLOAT"; hn.inputs["Name"].default_value = "heat"
        mr = N("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = s.live_particle_size * s.live_particle_size_end
        mr.inputs["To Max"].default_value = s.live_particle_size
        L(hn.outputs["Attribute"], mr.inputs["Value"])
        rv = N("FunctionNodeRandomValue"); rv.data_type = "FLOAT"
        rv.inputs["Min"].default_value, rv.inputs["Max"].default_value = 1.0 - s.live_particle_size_random, 1.0
        pn = N("GeometryNodeInputNamedAttribute"); pn.data_type = "INT"; pn.inputs["Name"].default_value = "pid"   # steady per particle
        L(pn.outputs["Attribute"], rv.inputs["ID"])
        mu = N("ShaderNodeMath"); mu.operation = "MULTIPLY"
        L(mr.outputs["Result"], mu.inputs[0]); L(rv.outputs["Value"], mu.inputs[1])
        L(mu.outputs[0], pts.inputs["Radius"])
        for i, n in enumerate((hn, mr, rv, mu)):
            n.location = (i * 180, -400)
    # the importer's 'heat' reaches Cycles as 0 on point clouds: store it again as an attribute of our own
    na = N("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = "heat"
    st = N("GeometryNodeStoreNamedAttribute"); st.data_type = "FLOAT"; st.domain = "POINT"; st.inputs["Name"].default_value = "tf_heat"
    L(pts.outputs[0], st.inputs["Geometry"]); L(na.outputs["Attribute"], st.inputs["Value"])
    mat = _sparks_material(name, s)
    sm = N("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat
    L(st.outputs[0], sm.inputs["Geometry"])
    out = N("NodeGroupOutput")
    L(sm.outputs[0], out.inputs[0])
    na.location = (520, -200)
    for i, n in enumerate((t, num, fmt, imp, pts, st, sm, out)):
        n.location = (i * 220 - 800, 0)
    mod = ob.modifiers.get("Sloppy Fire Sparks") or ob.modifiers.new("Sloppy Fire Sparks", "NODES")
    old = mod.node_group
    mod.node_group = ng
    if old and old.users == 0:
        bpy.data.node_groups.remove(old)
    return ob


def _sparks_material(name, s):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    custom = s.live_particle_color_mode == "CUSTOM"
    if s.live_particles not in PARTICLE_GLOWS:            # ash / debris: plain dark, rough bits lit by the scene
        b = N("ShaderNodeBsdfPrincipled"); out = N("ShaderNodeOutputMaterial"); out.location = (300, 0)
        c = (0.35, 0.33, 0.31) if s.live_particles == "ASH" else (0.04, 0.032, 0.026)
        b.inputs["Base Color"].default_value = (*(min(1.0, x * s.live_particle_brightness) for x in c), 1.0)
        b.inputs["Roughness"].default_value = 0.9
        if custom:                                         # colour over life: End (heat 0) .. Start (heat 1)
            a = N("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = "tf_heat"; a.location = (-500, 0)
            ramp = N("ShaderNodeValToRGB"); ramp.location = (-280, 0)
            el = ramp.color_ramp.elements
            el[0].color, el[1].color = (*s.live_particle_color_end, 1.0), (*s.live_particle_color, 1.0)
            L(a.outputs["Fac"], ramp.inputs["Fac"]); L(ramp.outputs["Color"], b.inputs["Base Color"])
        L(b.outputs[0], out.inputs["Surface"])
        return mat
    a = N("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = "tf_heat"
    ramp = N("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    el[0].color, el[1].color = (0.6, 0.03, 0.0, 1.0), (1.0, 0.45, 0.06, 1.0)
    if custom:
        el[0].color, el[1].color = (*s.live_particle_color_end, 1.0), (*s.live_particle_color, 1.0)
    mul = N("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 40.0 * s.live_particle_brightness
    em = N("ShaderNodeEmission"); out = N("ShaderNodeOutputMaterial")
    L(a.outputs["Fac"], ramp.inputs["Fac"]); L(a.outputs["Fac"], mul.inputs[0])
    L(ramp.outputs["Color"], em.inputs["Color"]); L(mul.outputs[0], em.inputs["Strength"])
    L(em.outputs[0], out.inputs["Surface"])
    for i, n in enumerate((a, ramp, mul, em, out)):
        n.location = (i * 220 - 500, 0)
    return mat


def _live_material(name, s, voxel, dyed=False):
    """Principled Volume for the baked grids. Colour follows the heat (dark red -> flame colour), brightness is
    heat^3 x flame. Colours are saturated on purpose: Blender's default AgX view turns bright orange into pale peach"""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial"); out.location = (700, 0)
    vol = N("ShaderNodeVolumePrincipled"); vol.location = (400, 0)
    vol.name = vol.label = "TF Smoke Density"
    vol.inputs["Density"].default_value = s.live_smoke_density / max(voxel, 1e-6) * 0.6
    vol.inputs["Color"].default_value = (*s.live_smoke_color, 1.0)
    if s.live_transmit > 0.0:                    # transmitted light: what passes through the smoke takes this colour
        vol.inputs["Absorption Color"].default_value = (*(1.0 + (c - 1.0) * s.live_transmit for c in s.live_transmit_color), 1.0)

    def attr(nm, y):
        a = N("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = nm; a.location = (-700, y)
        return a.outputs["Fac"]

    def curve(x, c, y):
        """The ramp curve of the viewport (Schlick's bias): x / ((1/a - 2)(1 - x) + 1), a = c/2 + 1/2; nothing at c = 0"""
        if abs(c) < 1e-4:
            return x
        a = min(max(c * 0.5 + 0.5, 0.02), 0.98)
        def M(op, i0, i1, dx):
            m = N("ShaderNodeMath"); m.operation = op; m.location = (-450 + dx, y + 120); m.use_clamp = op == "DIVIDE"
            for sock, v in ((m.inputs[0], i0), (m.inputs[1], i1)):
                if isinstance(v, float):
                    sock.default_value = v
                else:
                    L(v, sock)
            return m.outputs[0]
        cl = N("ShaderNodeClamp"); cl.location = (-560, y + 120); L(x, cl.inputs["Value"]); x = cl.outputs[0]
        den = M("ADD", M("MULTIPLY", M("SUBTRACT", 1.0, x, 0), 1.0 / a - 2.0, 60), 1.0, 120)
        out = M("DIVIDE", x, den, 180)
        out.node.name = out.node.label = "TF Ramp Curve"
        return out

    heat, flame = attr("temperature", -100), attr("flame", -400)
    ramp = N("ShaderNodeValToRGB"); ramp.location = (-250, 0)
    ramp.name = ramp.label = "TF Flame Color"
    rn = _ramp_nodes(s)
    if rn and s.live_flame_mode == "RAMP":                                     # the user's flame ramp over Ramp Start .. End
        _copy_ramp(rn[0], ramp.color_ramp, deepen=2.0)                         # deeper: AgX pales bright saturated colours
        mr = N("ShaderNodeMapRange"); mr.location = (-450, 0)
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = s.live_ramp_start, s.live_ramp_end
        L(heat, mr.inputs["Value"]); L(curve(mr.outputs["Result"], s.live_flame_ramp_curve, -350), ramp.inputs["Fac"])
    else:
        c = s.live_flame_color
        el = ramp.color_ramp.elements
        el[0].position, el[0].color = 0.15, (*[0.5 * x ** 3 for x in c], 1.0)    # cooling gas: dark, deep
        el[1].position, el[1].color = 1.0, (*[x ** 1.1 for x in c], 1.0)         # hottest: the flame colour
        mid = el.new(0.55); mid.color = (*[x ** 2.2 for x in c], 1.0)
        L(curve(heat, s.live_flame_ramp_curve, -350), ramp.inputs["Fac"])
    sr = None
    if rn and s.live_smoke_mode != "FLAT":                                     # smoke coloured by temperature or density
        sr = N("ShaderNodeValToRGB"); sr.location = (-250, 300)
        sr.name = sr.label = "TF Smoke Color"
        _copy_ramp(rn[1], sr.color_ramp)
        if s.live_smoke_mode == "TEMPERATURE":
            L(curve(heat, s.live_smoke_ramp_curve, 350), sr.inputs["Fac"])
        else:                                                                  # density 0 .. Density Range -> the ramp
            sm = N("ShaderNodeMapRange"); sm.location = (-450, 300); sm.name = sm.label = "TF Smoke Ramp Range"
            sm.inputs["From Max"].default_value = s.live_smoke_ramp_end
            L(attr("density", 300), sm.inputs["Value"]); L(curve(sm.outputs["Result"], s.live_smoke_ramp_curve, 350), sr.inputs["Fac"])
        L(sr.outputs["Color"], vol.inputs["Color"])
    if s.live_density_contrast > 0.0:            # crisp smoke: density x (d / (d + 0.15))^(3 contrast), as in the viewport
        d = attr("density", 700)
        a1 = N("ShaderNodeMath"); a1.operation = "ADD"; a1.location = (-500, 700); L(d, a1.inputs[0]); a1.inputs[1].default_value = 0.15 * s.live_smoke_ramp_end
        a2 = N("ShaderNodeMath"); a2.operation = "DIVIDE"; a2.location = (-350, 700); L(d, a2.inputs[0]); L(a1.outputs[0], a2.inputs[1])
        a3 = N("ShaderNodeMath"); a3.operation = "POWER"; a3.location = (-200, 700); L(a2.outputs[0], a3.inputs[0])
        a3.inputs[1].default_value = s.live_density_contrast * 3.0
        a4 = N("ShaderNodeMath"); a4.operation = "MULTIPLY"; a4.location = (-50, 700); a4.name = a4.label = "TF Density Contrast"
        L(a3.outputs[0], a4.inputs[0]); a4.inputs[1].default_value = vol.inputs["Density"].default_value
        L(a4.outputs[0], vol.inputs["Density"])
    if sr is not None and any(e.color[3] < 0.999 for e in sr.color_ramp.elements):   # the ramp's alpha: opacity, as in the viewport
        m = N("ShaderNodeMath"); m.operation = "MULTIPLY"; m.location = (150, 650); m.name = m.label = "TF Smoke Ramp Alpha"
        dens_in = vol.inputs["Density"]
        if dens_in.links:
            L(dens_in.links[0].from_socket, m.inputs[0])
        else:
            m.inputs[0].default_value = dens_in.default_value
        L(sr.outputs["Alpha"], m.inputs[1])
        L(m.outputs[0], dens_in)
    if dyed:                                                                   # coloured smoke from the emitters
        mix = N("ShaderNodeMix"); mix.data_type = "RGBA"; mix.location = (150, 300)
        mix.name = mix.label = "TF Smoke Dye"
        a_in, b_in = (next(i for i in mix.inputs if i.name == n and i.type == "RGBA") for n in ("A", "B"))
        fac = next(i for i in mix.inputs if i.name == "Factor" and i.type == "VALUE")
        res = next(o for o in mix.outputs if o.name == "Result" and o.type == "RGBA")
        src = vol.inputs["Color"].links[0].from_socket if vol.inputs["Color"].links else None
        if src is not None:
            L(src, a_in)
        else:
            a_in.default_value = (*s.live_smoke_color, 1.0)
        da = N("ShaderNodeAttribute"); da.attribute_type = "GEOMETRY"; da.attribute_name = "dye"; da.location = (-50, 450)
        L(da.outputs["Color"], b_in); L(attr("dye_weight", 500), fac)
        L(res, vol.inputs["Color"])
    cube = N("ShaderNodeMath"); cube.operation = "POWER"; cube.location = (-450, -300); cube.inputs[1].default_value = 3.0
    L(heat, cube.inputs[0])
    mul = N("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.location = (-250, -300)
    L(cube.outputs[0], mul.inputs[0]); L(flame, mul.inputs[1])
    strength = N("ShaderNodeMath"); strength.operation = "MULTIPLY"; strength.location = (-50, -300)
    strength.name = strength.label = "TF Flame Strength"
    L(mul.outputs[0], strength.inputs[0]); strength.inputs[1].default_value = s.live_brightness * 5.0
    L(ramp.outputs["Color"], vol.inputs["Emission Color"])
    if s.live_emission_mask != "NONE":           # glow only where it is dense / hot / burning
        src, k = {"DENSITY": ("density", 2.0), "TEMPERATURE": ("temperature", 1.0), "FLAME": ("flame", 1.5)}[s.live_emission_mask]
        m1 = N("ShaderNodeMath"); m1.operation = "MULTIPLY"; m1.use_clamp = True; m1.location = (-50, -480)
        L(attr(src, -480), m1.inputs[0]); m1.inputs[1].default_value = k
        m2 = N("ShaderNodeMix"); m2.data_type = "FLOAT"; m2.location = (100, -480)
        m2.inputs["Factor"].default_value = s.live_emission_mask_amount
        m2.inputs["A"].default_value = 1.0
        L(m1.outputs[0], m2.inputs["B"])
        m3 = N("ShaderNodeMath"); m3.operation = "MULTIPLY"; m3.location = (250, -300)
        m3.name = m3.label = "TF Emission Mask"
        L(strength.outputs[0], m3.inputs[0]); L(m2.outputs["Result"], m3.inputs[1])
        strength = m3
    L(strength.outputs[0], vol.inputs["Emission Strength"])
    if s.live_glow:     # inner glow: the baked 'fire_light' grid makes the smoke glow, per metre: density x glow
        g1 = N("ShaderNodeMath"); g1.operation = "MULTIPLY"; g1.location = (-50, -600)
        L(attr("density", -600), g1.inputs[0]); L(attr("fire_light", -800), g1.inputs[1])
        g2 = N("ShaderNodeMath"); g2.operation = "MULTIPLY"; g2.location = (150, -600)
        g2.name = g2.label = "TF Inner Glow"
        L(g1.outputs[0], g2.inputs[0]); g2.inputs[1].default_value = s.live_glow_strength * s.live_smoke_density / max(voxel, 1e-6) * 0.6
        em = N("ShaderNodeEmission"); em.location = (400, -400)
        em.inputs["Color"].default_value = (*_glow_color(s), 1.0)
        L(g2.outputs[0], em.inputs["Strength"])
        add = N("ShaderNodeAddShader"); add.location = (600, -100)
        L(vol.outputs["Volume"], add.inputs[0]); L(em.outputs["Emission"], add.inputs[1])
        L(add.outputs["Shader"], out.inputs["Volume"])
        out.location = (850, 0)
    else:
        L(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def _copy_ramp(src, dst, deepen=1.0):
    dst.interpolation, dst.color_mode, dst.hue_interpolation = src.interpolation, src.color_mode, src.hue_interpolation
    _set_ramp(dst, [(e.position, (*[c ** deepen for c in e.color[:3]], e.color[3])) for e in src.elements])


def _glow_color(s):
    """The colour the fire lights its smoke with: the flame ramp at 3/4 of its range, else a saturated flame colour"""
    rn = _ramp_nodes(s)
    if rn and s.live_flame_mode == "RAMP":
        return tuple(c ** 2.0 for c in rn[0].evaluate(s.live_ramp_start + (s.live_ramp_end - s.live_ramp_start) * 0.75)[:3])
    return tuple(x ** 1.6 for x in s.live_flame_color)


def _baked_volume(domain, sim, first_file, frame_start, count, s, dyed=False, dom_matrix=None):
    name = domain.name.replace("_LiveFire", "") + "_Baked"
    vol = bpy.data.objects.get(name)
    if vol is None or vol.type != "VOLUME":
        vol = bpy.data.objects.new(name, bpy.data.volumes.new(name))
        for col in domain.users_collection:
            col.objects.link(vol)
    v = vol.data
    v.filepath = bpy.path.relpath(first_file) if bpy.data.filepath else first_file
    v.is_sequence = True
    v.frame_start = frame_start
    v.frame_duration = count
    v.sequence_mode = "CLIP"
    v.grids.load()
    v.velocity_unit = "SECOND"                        # motion blur: Blender finds the grid 'velocity' (metres per second) itself
    v.velocity_scale = 1.0
    vs = sim.voxel_size()
    vol.matrix_world = (dom_matrix or domain.matrix_world) @ Matrix.Translation(sim.bmin + vs * 0.5)   # VDB voxel i sits at i * voxel size
    vol[LIVE_TAG + "_baked"] = domain.name
    vol[LIVE_TAG + "_grid"] = list(sim.N)                 # baked playback reads the VDBs back into textures of this size
    vol[LIVE_TAG + "_voxel"] = list(vs)
    BAKED.pop(vol.name, None)
    mat = _live_material(name, s, min(vs) * max(domain.matrix_world.to_scale()), dyed)
    old = vol.data.materials[:]
    vol.data.materials.clear()
    vol.data.materials.append(mat)
    for m in old:
        if m and m.users == 0:
            bpy.data.materials.remove(m)
    return vol


# ---------------------------------------------------------------- EEVEE preview
# Where a 3D View is in Material Preview or Rendered shading, the running fire is copied into a Volume object a few times
# a second. It has the bake's material, so EEVEE (or Cycles) lights it with the scene's lamps: their colour, strength, shadows.
SHADED = {"MATERIAL", "RENDERED"}
_PREVIEW = {}   # domain name -> state of its preview volume


def _preview_dir():
    d = os.path.join(bpy.app.tempdir or tempfile.gettempdir(), "sloppy_fire_preview")
    os.makedirs(d, exist_ok=True)
    return d


def _shaded_views():
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if a.type == "VIEW_3D" and a.spaces.active.shading.type in SHADED:
                return True
    return False


def _preview_name(domain_name):
    return domain_name.replace("_LiveFire", "") + "_Preview"


_MATERIAL_PROPS = ("live_smoke_density", "live_smoke_color", "live_flame_color", "live_flame_mode", "live_smoke_mode", "live_smoke_ramp_end", "live_flame_ramp_curve", "live_smoke_ramp_curve", "live_ramp_start",
                   "live_ramp_end", "live_glow", "live_glow_strength", "live_brightness", "live_density_contrast", "live_emission_mask",
                   "live_emission_mask_amount", "live_transmit", "live_transmit_color")


def _material_key(s, voxel, dyed):
    vals = tuple(tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v for v in (getattr(s, p) for p in _MATERIAL_PROPS))
    return vals + (_ramp_sig(s), round(voxel, 6), dyed)


def remove_preview(domain_name):
    st = _PREVIEW.pop(domain_name, None)
    vol = bpy.data.objects.get(_preview_name(domain_name))
    if vol is not None and vol.get(LIVE_TAG + "_preview") == domain_name:
        data, mats = vol.data, [m for m in vol.data.materials if m]
        bpy.data.objects.remove(vol)
        if data.users == 0:
            bpy.data.volumes.remove(data)
        for m in mats:
            if m.users == 0:
                bpy.data.materials.remove(m)
    if st and st.get("path") and os.path.exists(st["path"]):
        os.remove(st["path"])


def _update_preview(dom, sim, s):
    st = _PREVIEW.setdefault(dom.name, dict(n=0, t=0.0, frame=None, mkey=None, path=None))
    now = time.perf_counter()
    if now - st["t"] < 1.0 / max(bpy.context.scene.sloppy_fire.live_preview_rate, 0.1):
        return
    vs = sim.voxel_size()
    voxel = min(vs) * max(dom.matrix_world.to_scale())
    mkey = _material_key(s, voxel, "dye" in sim.tex)
    name = _preview_name(dom.name)
    vol = bpy.data.objects.get(name)
    fresh = vol is None
    if (st["frame"] == (sim.frame, id(sim)) and st["mkey"] == mkey and not fresh
            and st["path"] and os.path.exists(st["path"])):
        return                                                   # nothing new: a paused fire costs nothing
    st["t"] = now
    if vol is None or vol.type != "VOLUME":
        vol = bpy.data.objects.new(name, bpy.data.volumes.new(name))
        for col in dom.users_collection:
            col.objects.link(vol)
        vol[LIVE_TAG + "_preview"] = dom.name
        vol.hide_select = True
        vol.hide_render = True                                   # renders use the bake; the viewport shows the preview
        vol.data.display.density = 0.0                           # Solid shading keeps the fast GPU drawing
        st["mkey"] = None
    if st["frame"] != (sim.frame, id(sim)) or fresh or not (st["path"] and os.path.exists(st["path"])):
        st["n"] += 1
        path = os.path.join(_preview_dir(), f"{bpy.path.clean_name(dom.name)}_{st['n']:06d}.vdb")   # a new name: no stale cache
        glow = read_fire_light(sim, _box(dom, sim), s) if s.live_glow else None
        arr, dye = sim.read_scalars(), sim.read_dye()
        fade = _edge_fade(sim.N, s.live_edge_fade, s.live_bottom_fade)
        if fade is not None:
            arr = arr * fade[..., None]
            glow = glow * fade if glow is not None else None
            dye = dye * fade[..., None] if dye is not None else None
        _write_vdb(path, arr, vs, glow, None, dye)
        vol.data.filepath = path
        old, st["path"], st["frame"] = st["path"], path, (sim.frame, id(sim))
        if old and old != path and os.path.exists(old):
            os.remove(old)
    vol.matrix_world = dom.matrix_world @ Matrix.Translation(sim.bmin + vs * 0.5)   # VDB voxel i sits at i * voxel size
    if st["mkey"] != mkey:
        old = [m for m in vol.data.materials if m]
        vol.data.materials.clear()
        vol.data.materials.append(_live_material(name, s, voxel, "dye" in sim.tex))
        for m in old:
            if m.users == 0:
                bpy.data.materials.remove(m)
        st["mkey"] = mkey


def _preview_tick():
    try:
        scene = bpy.context.scene
        s = scene.sloppy_fire if scene else None
        if s is None:
            return 0.25
        for name in list(_PREVIEW):                              # fires that are gone
            if name not in SIMS or name not in bpy.data.objects:
                remove_preview(name)
        for o in [o for o in bpy.data.objects if o.get(LIVE_TAG + "_preview") and o[LIVE_TAG + "_preview"] not in SIMS]:
            remove_preview(o[LIVE_TAG + "_preview"])            # e.g. saved with the file: its temporary VDB is gone
        if not SIMS:
            return 0.25
        if not s.live_eevee_preview:
            for name in list(_PREVIEW):
                remove_preview(name)
            return 0.25
        if _shaded_views():
            for name, sim in list(SIMS.items()):
                dom = bpy.data.objects.get(name)
                if dom is not None and dom.visible_get():
                    _update_preview(dom, sim, fire_settings(dom))
    except Exception as e:                                       # a timer that raises is dropped by Blender: keep it alive
        print("Sloppy Fire preview:", e)
    return 0.03


# ---------------------------------------------------------------- colliders
class SLOPPYFIRE_OT_live_emitters(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_emitters"
    bl_label = "Add Selected as Emitters"
    bl_description = "The selected meshes burn too, in this fire. With several fires, select the fire's box last. Restart refits the box"
    bl_options = {"REGISTER", "UNDO"}
    remove: bpy.props.StringProperty(default="", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        names = list(domain.get("emitters", []))
        if self.remove:
            if len(names) <= 1:
                self.report({"WARNING"}, "A fire needs at least one emitter")
                return {"CANCELLED"}
            names = [n for n in names if n != self.remove]
            o = bpy.data.objects.get(self.remove)
            if o is not None and o.get(LIVE_TAG + "_emitter"):
                del o[LIVE_TAG + "_emitter"]
        else:
            skip = set(names) | set(domain.get("colliders", [])) | {domain.name}
            new = [o for o in context.selected_objects if o.type in EMITTER_TYPES and o.name not in skip and not o.get(LIVE_TAG)]
            if not new:
                self.report({"WARNING"}, "Select the meshes to set on fire, then the fire domain")
                return {"CANCELLED"}
            for o in new:
                o[LIVE_TAG + "_emitter"] = domain.name
            names += [o.name for o in new]
        domain["emitters"] = names
        new_sim(domain, context.scene.sloppy_fire, refit=True)
        _redraw()
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_colliders(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_colliders"
    bl_label = "Use Selected as Colliders"
    bl_description = "Fire and smoke flow around the selected meshes (they can move). With several fires, select the fire's box last"
    bl_options = {"REGISTER", "UNDO"}
    clear: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})
    masks: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})   # masks (erase the smoke inside) instead of colliders

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    @classmethod
    def description(cls, context, properties):
        if properties.masks:
            return ("The selected closed meshes erase the smoke and fire inside them; the flow goes through them (they can move). "
                    "With several fires, select the fire's box last")
        return cls.bl_description

    def execute(self, context):
        domain = find_live_domain(context)
        key = "masks" if self.masks else "colliders"
        if self.clear:
            domain[key] = []
        else:
            skip = set(domain.get("emitters", [])) | {domain.name}
            new = [o.name for o in context.selected_objects if o.type == "MESH" and o.name not in skip and not o.get(LIVE_TAG)]
            if not new:
                self.report({"WARNING"}, "Select the meshes (not the burning ones), then the fire domain")
                return {"CANCELLED"}
            domain[key] = sorted(set(domain.get(key, [])) | set(new))
        new_sim(domain, context.scene.sloppy_fire)
        _redraw()
        return {"FINISHED"}


# ---------------------------------------------------------------- presets
def _apply_look(s, key):
    _name, _desc, settings, flame, smoke = LOOKS[key]
    if flame or smoke or settings.get("live_flame_mode") == "RAMP" or settings.get("live_smoke_mode", "FLAT") != "FLAT":
        _ramps(s, create=True)
    for k, v in {**LOOK_BASE, **settings}.items():
        setattr(s, k, v)
    rn = _ramp_nodes(s)
    if rn:
        if flame:
            _set_ramp(rn[0], flame)
        if smoke:
            _set_ramp(rn[1], smoke)
    _redraw()


def _look_update(self, context):
    _apply_look(self, self.live_look)


_LOOK_ITEMS = []     # the built-in looks, then the user's own (look_manager.py); kept alive for Blender


def _look_items(self, context):
    if not _LOOK_ITEMS:
        _LOOK_ITEMS.extend((k, v[0], v[1], i) for i, k_v in enumerate(LOOKS.items()) for k, v in [k_v])
    return _LOOK_ITEMS


def _preset_look(key):
    cat, _name, _desc, over = PRESETS[key]
    if "look" in over:
        return over["look"]
    return {"FIRE": "NIGHT", "EXPLOSION": "BLAST", "SMOKE": "DAYLIGHT", "JET": "DEFAULT", "MAGIC": "NIGHT", "CLOUD": "DAYLIGHT", "LIQUID": "DAYLIGHT"}[cat]


def _ensure_ramps(self, context):
    if (self.live_flame_mode == "RAMP" or self.live_smoke_mode != "FLAT") and _ramps(self) is None:
        _ramps(self, create=True)


FILTER_PROPS = ("live_filter_sharpen", "live_filter_sharpen_what", "live_filter_dilate", "live_filter_dilate_what",
                "live_filter_motion_blur", "live_filter_modulation", "live_slice", "live_slice_from", "live_slice_to", "live_slice_soft")


def _filter_key(s):
    return tuple(getattr(s, k) for k in FILTER_PROPS)


FILTER_FIELDS = {"ALL": (1.0, 1.0, 1.0, 1.0), "SMOKE": (1.0, 0.0, 0.0, 0.0), "FIRE": (0.0, 1.0, 1.0, 1.0)}
FILTER_WHAT = [("ALL", "Smoke and Fire", "Both"), ("SMOKE", "Smoke", "Only the smoke density"),
               ("FIRE", "Fire", "Only the flames and the heat")]


def _pkeys(slot):
    return ("ppos", "pvel") if slot == 0 else (f"ppos{slot}", f"pvel{slot}")


def particle_systems(s):
    """[(slot, settings)] of the particle systems in use: slot 0 = the main settings, 1-3 = the fire's extra systems"""
    out = [(0, s)] if s.live_particles != "NONE" else []
    extra = psystems_of(s)
    for i, ps in enumerate(extra[:3]):
        if ps.live_particles != "NONE":
            out.append((i + 1, ps))
    return out


def _set_particle_kind(self, context):
    for k, v in PARTICLE_KINDS.get(self.live_particles, {}).items():
        setattr(self, k, v)


PRESET_SPECIAL = ("look", "after", "ramp", "smoke_ramp", "ramp_mode", "smoke_ramp_mode", "forces", "emitter", "emitter_scale", "mesh_box")
_PRESET_ITEMS = {}   # kept alive here: Blender needs the dynamic enum items to stay referenced


_PREVIEWS = {}


THUMB_PATHS = {}     # preset key -> the user's own picture (preset_manager fills it); else thumbs/<KEY>.png of the add-on


def _thumb(key):
    """Icon id of a preset's thumbnail (the user's own, else thumbs/<KEY>.png made by promo/make_thumbs.py), 0 if there is none"""
    pc = _PREVIEWS.get("pc")
    if pc is None:
        return 0
    path = THUMB_PATHS.get(key)
    if not path or not os.path.isfile(path):
        path = os.path.join(os.path.dirname(__file__), "thumbs", f"{key}.png")
    if not os.path.isfile(path):
        return 0
    pid = f"{key}:{os.path.getmtime(path):.0f}"            # a new picture gets a new preview (Blender caches them by name)
    if pid not in pc:
        pc.load(pid, path, "IMAGE")
    return pc[pid].icon_id


def _preset_items(self, context):
    cat = self.live_preset_category
    if cat not in _PRESET_ITEMS:
        items = [(k, v) for k, v in PRESETS.items() if v[0] == cat]     # numbered by place in the category, as files store it
        _PRESET_ITEMS[cat] = [(k, v[1], v[2], _thumb(k), i) for i, (k, v) in enumerate(items)]
    return _PRESET_ITEMS[cat]


def used_preset(s):
    """The preset the settings came from (the last one applied); the browsed one in the list until one was applied"""
    return s.live_preset_used if s.live_preset_used in PRESETS else s.live_preset


def show_preset(s, key):
    """Show key in the Category / Preset lists without applying it"""
    s["live_preset_category"] = [c[0] for c in CATEGORIES].index(PRESETS[key][0])
    for item in _preset_items(s, bpy.context):
        if item[0] == key:
            s["live_preset"] = item[4]


def apply_preset(s, key=None):
    """Set every setting to the preset's (the one shown in the list when key is None) and restart the fire"""
    key = key or s.live_preset
    if key not in PRESETS:
        return
    if key != s.live_preset:
        show_preset(s, key)
    s.live_preset_used = key
    _apply_preset_settings(s, key)


def _scene_has_fire(context):
    return any(o.get(LIVE_TAG) for o in context.scene.objects)


def _pick_preset(self, context):
    """Picking a preset in the list only shows it (Apply sets it), so a fire you changed is not lost. No fire yet: applied at once"""
    if isinstance(self.id_data, bpy.types.Scene):
        apply_preset(self)
    _redraw()


def _apply_preset_settings(self, key):
    over = PRESETS[key][3]

    def put(k, v):
        try:
            setattr(self, k, v)
        except (AttributeError, TypeError, ValueError):     # a user preset from another version: skip what doesn't fit
            pass

    for k, v in {**BASE, **over}.items():
        if k not in PRESET_SPECIAL:
            put(k, v)
    owner = self.id_data                                       # a fire on the user's own meshes: the box size for those
    if any(AUTO_EMITTER not in bpy.data.objects[n] for n in owner.get("emitters", []) if n in bpy.data.objects):
        _mesh_box(self, key)
    look = _preset_look(key)
    _apply_look(self, look)
    for k, v in over.get("after", {}).items():                 # the preset's own changes to its look
        put(k, v)
    for i, k in enumerate(("ramp", "smoke_ramp")):           # flame ramp (built-ins and user presets), smoke ramp (user presets)
        if over.get(k):
            _ramps(self, create=True)
            r = _ramp_nodes(self)[i]
            _set_ramp(r, [(float(p), tuple(float(c) for c in col)) for p, col in over[k]])
            for a, v in over.get(k + "_mode", {}).items():
                try:
                    setattr(r, a, v)
                except (TypeError, ValueError):
                    pass
    self["live_look"] = list(LOOKS).index(look)       # show it as picked, without applying it twice
    same = _owner_settings(self)
    for name in list(SIMS):                           # the preset's own force objects
        dom = bpy.data.objects.get(name)
        if dom is not None and same(fire_settings(dom)):
            _reshape_auto_emitter(bpy.context, self, dom)
            _preset_forces(bpy.context, self, dom)
    _restart_all(self)


def _set_category(self, context):
    self.live_preset = _preset_items(self, context)[0][0]   # its first preset (shown; applied only when the scene has no fire yet)


def _restart_all(s, context=None):
    """Settings that change the grid (resolution, size): rebuild the running fires that use these settings"""
    same = _owner_settings(s)
    for name in list(SIMS):
        dom = bpy.data.objects.get(name)
        if dom and same(fire_settings(dom)):
            new_sim(dom, s, refit=True)
    _redraw()


def _set_seed(self, context):
    """Seed changed: the running fires that use these settings start over (a preset that leaves it as it is does not restart them here)"""
    same = _owner_settings(self)
    for name, sim in list(SIMS.items()):
        dom = bpy.data.objects.get(name)
        if dom and getattr(sim, "seed", self.live_seed) != self.live_seed and same(fire_settings(dom)):
            new_sim(dom, self, refit=True)
    _redraw()


class SLOPPYFIRE_OT_live_variation(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_variation"
    bl_label = "New Variation"
    bl_description = ("Start this fire again with another Seed: the same settings, but other flames, gusts, bursts and sparks. "
                      "Ctrl click: back to Seed 0, the fire as the preset made it")
    bl_options = {"REGISTER", "UNDO"}
    reset: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def invoke(self, context, event):
        self.reset = event.ctrl
        return self.execute(context)

    def execute(self, context):
        import random
        s = fire_settings(find_live_domain(context))
        new = 0
        while not self.reset and new in (0, s.live_seed):
            new = random.randint(1, 9999)
        s["live_seed"] = new                                   # (without the update: Restart below does it, once)
        SLOPPYFIRE_OT_live_reset.execute(self, context)
        self.report({"INFO"}, f"Seed {new}")
        return {"FINISHED"}


def _set_quality(self, context):
    self.live_resolution = QUALITY[self.live_quality]
    _restart_all(self)


class SLOPPYFIRE_PT_live(bpy.types.Panel):
    bl_label = "Live GPU Fire"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sloppy Fire"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = active_settings(context)
        domain = find_live_domain(context)
        col = layout.column()
        col.prop(s, "live_preset_category")
        row = col.row(align=True)
        row.prop(s, "live_preset")
        used = used_preset(s)
        row.popover("SLOPPYFIRE_PT_preset_manager", text="", icon="PRESET")   # save / update / restore presets (preset_manager.py)
        if _PREVIEWS.get("pc") is not None:
            layout.template_icon_view(s, "live_preset", show_labels=True, scale=5.0, scale_popup=4.0)
        row = layout.row(align=True)                        # right under the pictures: apply the one shown, or mix it in
        sub = row.row(align=True)
        # one button: meshes that don't burn yet selected (or no fire at all): a new fire with the preset shown;
        # else the preset goes onto the selected fire
        fresh = context.active_object in _fresh_selection(context)
        if domain is None or fresh:
            sub.operator(SLOPPYFIRE_OT_live_start.bl_idname, text="Add Fire to Selected" if fresh else "Add Fire", icon="ADD")
        else:
            sub.alert = s.live_preset != used               # red: a preset picked but not applied yet
            sub.operator(SLOPPYFIRE_OT_live_apply_preset.bl_idname, text="Apply Preset", icon="CHECKMARK")
        row.operator("sloppyfire.preset_mix_open", text="", icon="UV_SYNC_SELECT")   # compare / mix with a preset (preset_mix.py)
        if used in PRESETS and _scene_has_fire(context):    # the preset the settings came from: reset to it, or save into it
            row = layout.row(align=True)
            row.label(text="In use: " + PRESETS[used][1], icon_value=_thumb(used))
            row.operator(SLOPPYFIRE_OT_live_restore_preset.bl_idname, text="", icon="LOOP_BACK")
            row.operator("sloppy_fire.preset_update", text="", icon="FILE_REFRESH")
        if _scene_has_fire(context):
            from . import preset_manager                    # (imports live itself: not at the top)
            preset_manager.draw_snapshot(layout, context)   # A / B with a snapshot of the settings
        layout.row().prop(s, "live_quality", expand=True)
        if domain is None:
            layout.operator_menu_enum("sloppy_fire.live_add_shape", "kind", text="Add Fire with a Shape", icon="MESH_ICOSPHERE")
            col = layout.column()
            col.prop(s, "live_width")
            col.prop(s, "live_height")
            return
        sim = SIMS.get(domain.name)
        playing = domain.name in _PLAYING
        if len([o for o in sc_objs(context) if o.get(LIVE_TAG)]) > 1:
            layout.label(text=domain.name, icon="OUTLINER_OB_VOLUME")
        row = layout.row(align=True)
        row.operator(SLOPPYFIRE_OT_live_play.bl_idname, text="Pause" if playing else "Play", icon="PAUSE" if playing else "PLAY")
        row.operator(SLOPPYFIRE_OT_live_step.bl_idname, text="", icon="FRAME_NEXT")
        row.operator(SLOPPYFIRE_OT_live_reset.bl_idname, icon="FILE_REFRESH")
        row.operator(SLOPPYFIRE_OT_live_frame.bl_idname, text="", icon="ZOOM_SELECTED")
        row = layout.row(align=True)
        row.prop(s, "live_seed")
        row.operator(SLOPPYFIRE_OT_live_variation.bl_idname, text="", icon="RNDCURVE")
        if sim:
            layout.label(text=f"Grid {sim.N[0]} x {sim.N[1]} x {sim.N[2]}, step {sim.frame}")
        sc = context.scene
        r0, r1 = _bake_range(sc, domain)
        row = layout.row(align=True)
        row.operator(SLOPPYFIRE_OT_live_bake.bl_idname, icon="FILE_VOLUME", text=f"Bake to VDB (frames {r0}-{r1})")
        info = _resume_info(context, domain)
        if info is not None:                                  # a cancelled bake that can go on
            at = f"frame {info['frame']}" if info["frame"] <= info["r1"] else "loop"
            row.operator(SLOPPYFIRE_OT_live_bake.bl_idname, icon="PLAY", text=f"Resume ({at})").resume = True
        vols = [v for v in _baked_volumes(sc) if v.get(LIVE_TAG + "_baked") == domain.name]
        if vols:
            layout.prop(sc.sloppy_fire, "live_show_bake", toggle=True, icon="PLAY" if sc.sloppy_fire.live_show_bake else "HIDE_OFF")
            if vols[0].get(LIVE_TAG + "_hash") not in (None, _sim_hash(context, domain)):
                layout.label(text="Settings changed since the bake: bake again", icon="ERROR")
        layout.operator(SLOPPYFIRE_OT_live_remove.bl_idname, icon="TRASH")


# a setting that does nothing while another one is off: its row is greyed out (still editable, as Blender does)
IDLE = {
    "live_vorticity_size": lambda s: s.live_vorticity <= 0.0 and s.live_flame_vorticity <= 0.0,
    "live_smoke_vorticity_size": lambda s: s.live_smoke_vorticity <= 0.0,
    "live_shred_heat": lambda s: s.live_shredding <= 0.0,
    "live_shred_width": lambda s: s.live_shredding <= 0.0,
    "live_shred_size": lambda s: s.live_shredding <= 0.0,
    "live_bursts": lambda s: s.live_emit_duration <= 0.0,
    "live_burst_gap": lambda s: s.live_emit_duration <= 0.0 or s.live_bursts < 2,
    "live_burst_random": lambda s: s.live_emit_duration <= 0.0 or s.live_bursts < 2,
    "live_emit_noise_size": lambda s: s.live_emit_noise <= 0.0,
    "live_emit_noise_speed": lambda s: s.live_emit_noise <= 0.0,
    "live_turbulence_size": lambda s: s.live_turbulence <= 0.0,
    "live_jet_rotate": lambda s: not any(s.live_jet),
    "live_follow_object": lambda s: not s.live_follow,
    "live_limiter": lambda s: s.live_sharpness <= 0.0,
    "live_smoke_weight": lambda s: s.live_smoke_amount <= 0.0,
    "live_dissipation": lambda s: s.live_smoke_amount <= 0.0,
}


class _LiveSub:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sloppy Fire"
    bl_parent_id = "SLOPPYFIRE_PT_live"
    bl_options = {"DEFAULT_CLOSED"}
    props = ()

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def draw(self, context):
        self.layout.use_property_split = True
        self.layout.use_property_decorate = False
        col = self.layout.column()
        for p in self.props:
            self.draw_prop(context, col, context.scene.sloppy_fire if p in SCENE_PROPS else active_settings(context), p)

    def draw_prop(self, context, layout, s, p):
        if p in IDLE and IDLE[p](s):
            layout = layout.column()
            layout.active = False
        layout.prop(s, p)


class SLOPPYFIRE_PT_live_sim(_LiveSub, bpy.types.Panel):
    bl_label = "Simulation"
    bl_options = set()

    # (layout panel id, label, closed by default, property shown in the header or None, props): the order of the gas, from the box to the solver
    GROUPS = (
        ("tf_sim_domain", "Domain", False, None, ("live_resolution", "live_fine_smoke", "live_fire_size_lock", "live_fire_size", "live_width", "live_height", "live_follow", "live_follow_object",
                                                  "live_fit_path", "live_closed_sides", "live_closed_top")),
        ("tf_sim_emission", "Emission", False, None, ("live_emit_from", "live_solid_emitter", "live_fuel", "live_emit_noise",
                                                      "live_emit_noise_size", "live_emit_noise_speed")),
        ("tf_sim_timing", "Timing", True, "live_emit_duration", ("live_bursts", "live_burst_gap", "live_burst_random")),
        ("tf_sim_burn", "Combustion", False, None, ("live_burn_rate", "live_flame_life", "live_cooling", "live_expansion")),
        ("tf_sim_motion", "Motion", False, None, ("live_buoyancy", "live_drag", "live_vorticity", "live_flame_vorticity", "live_vorticity_size",
                                                       "live_smoke_vorticity", "live_smoke_vorticity_size")),
        ("tf_sim_shred", "Shredding", True, "live_shredding", ("live_shred_heat", "live_shred_width", "live_shred_size")),
        ("tf_sim_smoke", "Smoke", False, "live_smoke_amount", ("live_smoke_weight", "live_dissipation")),
        ("tf_sim_solver", "Detail", True, None, ("live_sharpness", "live_limiter", "live_flow_detail")),
    )

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = active_settings(context)
        domain = find_live_domain(context)
        for pid, label, closed, head, props in self.GROUPS:
            header, body = layout.panel(pid, default_closed=closed)
            if head is None:
                header.label(text=label)
            else:                                           # the main value stays visible while the group is closed
                header.use_property_split = False
                header.label(text=label)
                header.prop(s, head, text="")
            if body is None:
                continue
            if pid == "tf_sim_domain" and domain is not None and domain.get(LIVE_TAG + "_manual_box"):
                box = body.box()
                box.label(text="Box edited by hand: kept as it is", icon="CUBE")
                box.operator(SLOPPYFIRE_OT_live_fit_box.bl_idname, icon="SHADING_BBOX")
            col = body.column()
            for p in props:
                self.draw_prop(context, col, s, p)

    def draw_prop(self, context, layout, s, p):
        if p == "live_fire_size" and not s.live_fire_size_lock:
            return
        domain = find_live_domain(context)
        if p in ("live_width", "live_height", "live_fit_path") and domain is not None and domain.get(LIVE_TAG + "_manual_box"):
            layout = layout.column()
            layout.active = False
        super().draw_prop(context, layout, s, p)
    props = ("live_resolution", "live_fine_smoke", "live_width", "live_height", "live_follow", "live_follow_object", "live_fit_path", "live_closed_sides", "live_closed_top",
             "live_emit_from", "live_solid_emitter", "live_fuel", "live_burn_rate", "live_buoyancy", "live_smoke_weight", "live_drag", "live_dissipation",
             "live_vorticity", "live_vorticity_size",
             "live_flame_vorticity", "live_smoke_vorticity", "live_smoke_vorticity_size", "live_shredding", "live_shred_heat", "live_shred_width", "live_shred_size", "live_cooling", "live_flame_life",
             "live_smoke_amount", "live_expansion", "live_emit_duration", "live_bursts", "live_burst_gap", "live_burst_random", "live_emit_noise",
             "live_emit_noise_size", "live_emit_noise_speed", "live_sharpness", "live_limiter", "live_flow_detail", "live_seed")


class SLOPPYFIRE_PT_live_forces(_LiveSub, bpy.types.Panel):
    bl_label = "Emitters, Forces & Colliders"
    props = ("live_wind", "live_turbulence", "live_turbulence_size", "live_jet", "live_jet_rotate")

    def draw(self, context):
        super().draw(context)
        domain = find_live_domain(context)
        cols = domain.get("colliders", [])
        row = self.layout.row(align=True)
        row.operator(SLOPPYFIRE_OT_live_colliders.bl_idname, icon="MOD_PHYSICS",
                     text=f"Colliders: {len(cols)}" if cols else "Use Selected as Colliders")
        if cols:
            row.operator(SLOPPYFIRE_OT_live_colliders.bl_idname, text="", icon="X").clear = True
        masks = domain.get("masks", [])
        row = self.layout.row(align=True)
        row.operator(SLOPPYFIRE_OT_live_colliders.bl_idname, icon="MOD_MASK",
                     text=f"Masks: {len(masks)}" if masks else "Use Selected as Masks").masks = True
        if masks:
            op = row.operator(SLOPPYFIRE_OT_live_colliders.bl_idname, text="", icon="X")
            op.clear, op.masks = True, True
        box = self.layout.box()
        box.label(text="Emitters", icon="MOD_PARTICLES")
        sim = SIMS.get(domain.name)
        surf = getattr(sim, "surf", None)
        for n in domain.get("emitters", []):
            row = box.row()
            eo = bpy.data.objects.get(n)
            if eo is not None:                                       # this emitter's own settings: fold out
                row.prop(eo.sloppy_fire_emitter, "show_expanded", text="", emboss=False,
                         icon="TRIA_DOWN" if eo.sloppy_fire_emitter.show_expanded else "TRIA_RIGHT")
            row.label(text=n, icon="MESH_DATA" if n in bpy.data.objects else "ERROR")
            row.operator(SLOPPYFIRE_OT_live_emitters.bl_idname, text="", icon="X", emboss=False).remove = n
            if surf is not None and n in sim.emitter_names:          # the emitter carries tf_ attributes (Geometry Nodes)
                names = surf.attr_names[sim.emitter_names.index(n)]
                if names:
                    box.label(text="Uses " + ", ".join(names), icon="GEOMETRY_NODES")
            if eo is not None and eo.sloppy_fire_emitter.show_expanded:
                _draw_emitter_settings(box, eo)
        box.operator(SLOPPYFIRE_OT_live_emitters.bl_idname, icon="ADD")
        box.operator_menu_enum("sloppy_fire.live_add_shape", "kind", icon="MESH_ICOSPHERE")      # (emitter_shapes.py)
        box.operator(SLOPPYFIRE_OT_live_emitter_nodes.bl_idname, icon="GEOMETRY_NODES")
        self.layout.label(text="Add Force:")
        row = self.layout.row(align=True)
        for k, t, i in (("LINE", "Line", "FORCE_FORCE"), ("EDDIES", "Eddies", "FORCE_VORTEX"), ("RING", "Ring", "MESH_CIRCLE"),
                        ("FIELD", "Field", "FORCE_MAGNETIC")):
            row.operator(SLOPPYFIRE_OT_live_add_force.bl_idname, text=t, icon=i).kind = k
        row = self.layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for k, t, i in (("WIND", "Wind", "FORCE_WIND"), ("VORTEX", "Vortex", "FORCE_VORTEX"), ("FORCE", "Force", "FORCE_FORCE"),
                        ("TURBULENCE", "Turbulence", "FORCE_TURBULENCE"), ("DRAG", "Drag", "FORCE_DRAG")):
            row.operator(SLOPPYFIRE_OT_live_add_field.bl_idname, text=t, icon=i).kind = k
        forces = [o for o in context.scene.objects if o.type == "EMPTY" and o.sloppy_fire_force.kind != "NONE"]
        self.layout.prop(context.scene.sloppy_fire, "live_field_collection")
        bfields = _field_objects(context.scene)
        for o in forces:
            box = self.layout.box()
            box.label(text=o.name, icon="FORCE_FORCE")
            if o == context.active_object or len(forces) + len(bfields) <= 2:
                _draw_force(box, o)
        for k, o in enumerate(bfields):
            box = self.layout.box()
            box.label(text=o.name + ("" if k < 8 else "  (only 8 are used)"), icon="FORCE_" + o.field.type)
            if o == context.active_object or len(forces) + len(bfields) <= 2:
                _draw_blender_field(box, o)


# ---------------------------------------------------------------- colour ramp presets
# built-in ramps (always there) and the user's own, saved in the extension's user folder (all .blend files, kept across updates)
def _builtin_ramps():
    from .live_presets import INFERNO_RAMP, CINEMA_RAMP, HEAT_SMOKE
    own = {k: PRESETS[k][3]["ramp"] for k in ("ENERGY_BALL", "FAIRY_DUST") if k in PRESETS and "ramp" in PRESETS[k][3]}
    out = {"Fire": FLAME_RAMP, "Inferno": INFERNO_RAMP, "Cinematic": CINEMA_RAMP}
    if "ENERGY_BALL" in own:
        out["Blue Energy"] = own["ENERGY_BALL"]
    if "FAIRY_DUST" in own:
        out["Fairy Blue"] = own["FAIRY_DUST"]
    out.update({"Grey Smoke": SMOKE_RAMP, "Heat Smoke": HEAT_SMOKE})
    return {k: dict(stops=[list((p, list(c))) for p, c in v]) for k, v in out.items()}


def user_dir(*sub, create=True):
    """The user's own Sloppy Fire presets: <Blender user scripts>/presets/sloppy_fire/<sub...> (kept across add-on updates and
    re-installs; plain files that can be copied or shared). effects/<Category>/ = effect presets, ramps/ = colour ramp presets"""
    path = os.path.join(bpy.utils.user_resource("SCRIPTS"), "presets", "sloppy_fire", *sub)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def safe_name(name):
    """A preset name as a file name (no path separators or characters some systems refuse)"""
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name).strip(" .") or "Preset"


def write_json(path, data):
    import json
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)                                  # never leaves a half-written file


def _migrate_ramps():
    """Ramp presets saved by 0.4 (one ramp_presets.json in the extension's user folder) -> one file per ramp in ramps/"""
    import json
    try:
        old = os.path.join(bpy.utils.extension_path_user(__package__, create=False), "ramp_presets.json")
    except (ValueError, KeyError):
        return
    if not os.path.isfile(old):
        return
    try:
        with open(old) as f:
            data = json.load(f)
        for name, p in (data.items() if isinstance(data, dict) else ()):
            path = os.path.join(user_dir("ramps"), safe_name(name) + ".json")
            if not os.path.exists(path):
                write_json(path, dict(p, name=name))
        os.replace(old, old + ".moved")                     # kept, in case: the ramps now live in presets/sloppy_fire/ramps
    except (OSError, ValueError):
        pass


def _user_ramps():
    """{name: ramp} of the user's ramp presets (presets/sloppy_fire/ramps/*.json)"""
    import json
    out = {}
    folder = user_dir("ramps", create=False)
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
        if f.endswith(".json"):
            try:
                with open(os.path.join(folder, f)) as fh:
                    p = json.load(fh)
                if isinstance(p, dict) and p.get("stops"):
                    out[p.get("name") or f[:-5]] = p
            except (OSError, ValueError):
                pass
    return out


def _ramp_path(name):
    return os.path.join(user_dir("ramps"), safe_name(name) + ".json")


def _ramp_of(kind, s):
    rn = _ramp_nodes(s)
    return None if rn is None else rn[0 if kind == "flame" else 1]


def _ramp_icon(p):
    """A small swatch of the ramp (left to right, transparent parts over dark grey) for the preset list; 0 when it cannot be made"""
    pc = _PREVIEWS.get("ramps")
    stops = p.get("stops") or []
    if pc is None or not stops:
        return 0
    key = repr(stops) + str(p.get("interpolation", ""))
    if key not in pc:
        stops = sorted(((float(s[0]), [float(c) for c in s[1]]) for s in stops), key=lambda s: s[0])
        W = H = 32
        row = []
        for x in range(W):
            t = x / (W - 1)
            if t <= stops[0][0]:
                c = stops[0][1]
            elif t >= stops[-1][0]:
                c = stops[-1][1]
            elif p.get("interpolation") == "CONSTANT":
                c = [s for s in stops if s[0] <= t][-1][1]
            else:
                i = next(k for k in range(1, len(stops)) if stops[k][0] >= t)
                (p0, c0), (p1, c1) = stops[i - 1], stops[i]
                f = (t - p0) / max(p1 - p0, 1e-6)
                c = [a + (b - a) * f for a, b in zip(c0, c1)]
            a = c[3] if len(c) > 3 else 1.0
            row.extend([c[0] * a + 0.12 * (1 - a), c[1] * a + 0.12 * (1 - a), c[2] * a + 0.12 * (1 - a), 1.0])
        icon = pc.new(key)
        icon.image_size = (W, H)
        icon.image_pixels_float = row * H
    return pc[key].icon_id


class SLOPPYFIRE_OT_ramp_preset_apply(bpy.types.Operator):
    bl_idname = "sloppy_fire.ramp_preset_apply"
    bl_label = "Use Ramp Preset"
    bl_description = "Replace this colour ramp with the preset"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    kind: bpy.props.StringProperty(default="flame", options={"SKIP_SAVE"})
    name: bpy.props.StringProperty(options={"SKIP_SAVE"})
    builtin: bpy.props.BoolProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        p = (_builtin_ramps() if self.builtin else _user_ramps()).get(self.name)
        if not p or not p.get("stops"):
            self.report({"WARNING"}, f"No ramp preset '{self.name}'")
            return {"CANCELLED"}
        s = active_settings(context)
        _ramps(s, create=True)
        r = _ramp_of(self.kind, s)
        _set_ramp(r, [(float(pos), tuple(float(c) for c in col)) for pos, col in p["stops"]])
        for k, dflt in (("interpolation", "LINEAR"), ("color_mode", "RGB"), ("hue_interpolation", "NEAR")):
            try:                                         # a preset without them (the built-ins) is plain linear RGB
                setattr(r, k, p.get(k, dflt))
            except (TypeError, ValueError):
                pass
        _redraw()
        return {"FINISHED"}


class SLOPPYFIRE_OT_ramp_preset_save(bpy.types.Operator):
    bl_idname = "sloppy_fire.ramp_preset_save"
    bl_label = "Save Ramp Preset"
    bl_description = "Save this colour ramp under a name, for every file. The same name replaces the saved ramp"
    bl_options = {"REGISTER", "INTERNAL"}
    kind: bpy.props.StringProperty(default="flame", options={"SKIP_SAVE"})
    name: bpy.props.StringProperty(name="Name", default="My Ramp")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, confirm_text="Save")

    def execute(self, context):
        r = _ramp_of(self.kind, active_settings(context))
        name = self.name.strip()
        if r is None or not name:
            return {"CANCELLED"}
        data = dict(name=name, stops=[[round(e.position, 5), [round(c, 5) for c in e.color]] for e in r.elements],
                    interpolation=r.interpolation, color_mode=r.color_mode, hue_interpolation=r.hue_interpolation)
        try:
            write_json(_ramp_path(name), data)
        except OSError as e:
            self.report({"ERROR"}, f"Could not save the ramp preset: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved ramp preset '{name}'")
        return {"FINISHED"}


class SLOPPYFIRE_OT_ramp_preset_delete(bpy.types.Operator):
    bl_idname = "sloppy_fire.ramp_preset_delete"
    bl_label = "Delete Ramp Preset"
    bl_description = "Delete this saved ramp preset (for every file)"
    bl_options = {"REGISTER", "INTERNAL"}
    name: bpy.props.StringProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, title=f"Delete ramp preset '{self.name}'?", confirm_text="Delete")

    def execute(self, context):
        path = _ramp_path(self.name)
        if not os.path.isfile(path):
            return {"CANCELLED"}
        try:
            os.remove(path)
        except OSError as e:
            self.report({"ERROR"}, f"Could not delete the ramp preset: {e}")
            return {"CANCELLED"}
        return {"FINISHED"}


class _RampPresets:
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"          # only shown as a popover
    bl_label = "Ramp Presets"
    kind = "flame"

    def draw(self, context):
        lay = self.layout
        lay.ui_units_x = 11
        col = lay.column(align=True)
        col.label(text="Built-in")
        for name, p in _builtin_ramps().items():
            op = col.operator(SLOPPYFIRE_OT_ramp_preset_apply.bl_idname, text=name, icon_value=_ramp_icon(p))
            op.kind, op.name, op.builtin = self.kind, name, True
        lay.separator()
        col = lay.column(align=True)
        col.label(text="Saved")
        user = _user_ramps()
        if not user:
            col.label(text="None yet", icon="INFO")
        for name in sorted(user, key=str.lower):
            row = col.row(align=True)
            op = row.operator(SLOPPYFIRE_OT_ramp_preset_apply.bl_idname, text=name, icon_value=_ramp_icon(user[name]))
            op.kind, op.name, op.builtin = self.kind, name, False
            row.operator(SLOPPYFIRE_OT_ramp_preset_delete.bl_idname, text="", icon="X").name = name
        lay.separator()
        lay.operator(SLOPPYFIRE_OT_ramp_preset_save.bl_idname, text="Save Current Ramp...", icon="ADD").kind = self.kind


class SLOPPYFIRE_PT_ramp_presets_flame(_RampPresets, bpy.types.Panel):
    kind = "flame"


class SLOPPYFIRE_PT_ramp_presets_smoke(_RampPresets, bpy.types.Panel):
    kind = "smoke"


class SLOPPYFIRE_PT_live_look(_LiveSub, bpy.types.Panel):
    bl_label = "Look"
    bl_options = set()

    def draw(self, context):
        s = active_settings(context)
        lay = self.layout
        row = lay.row()
        grid = row.grid_flow(row_major=True, columns=4, even_columns=True, align=True)
        for k in LOOKS:
            grid.prop_enum(s, "live_look", k)
        row.popover("SLOPPYFIRE_PT_look_manager", text="", icon="PRESET")
        rn = _ramp_nodes(s)
        col = lay.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(s, "live_flame_mode")
        if s.live_flame_mode == "RAMP" and rn:
            col.popover(SLOPPYFIRE_PT_ramp_presets_flame.__name__, text="Ramp Presets", icon="PRESET")
            col.template_color_ramp(s.live_ramps.nodes["flame"], "color_ramp", expand=True)
            col.prop(s, "live_ramp_start")
            col.prop(s, "live_ramp_end")
        else:
            col.prop(s, "live_flame_color")
        col.prop(s, "live_flame_ramp_curve", slider=True)
        col.prop(s, "live_flame_source")
        col.prop(s, "live_brightness")
        col.prop(s, "live_white_core")
        col.prop(s, "live_cracks")
        col.separator()
        col.prop(s, "live_smoke_mode")
        if s.live_smoke_mode != "FLAT" and rn:
            col.popover(SLOPPYFIRE_PT_ramp_presets_smoke.__name__, text="Ramp Presets", icon="PRESET")
            col.template_color_ramp(s.live_ramps.nodes["smoke"], "color_ramp", expand=True)
            col.prop(s, "live_smoke_ramp_curve", slider=True)
        else:
            col.prop(s, "live_smoke_color")
        row = col.row(align=True)
        row.prop(s, "live_smoke_ramp_end")
        row.operator(SLOPPYFIRE_OT_live_measure_density.bl_idname, text="", icon="EYEDROPPER")
        col.prop(s, "live_smoke_density")
        col.prop(s, "live_density_contrast")
        col.prop(s, "live_transmit")
        sub = col.column()
        sub.active = s.live_transmit > 0.0
        sub.prop(s, "live_transmit_color")
        col.prop(s, "live_emission_mask")
        sub = col.column()
        sub.active = s.live_emission_mask != "NONE"
        sub.prop(s, "live_emission_mask_amount")
        dom = find_live_domain(context)
        sim = SIMS.get(dom.name) if dom else None
        names = sim.emitter_names if sim else [n for n in (dom.get("emitters", []) if dom else [])]
        emitters = [bpy.data.objects[n] for n in names if n in bpy.data.objects]
        if emitters:
            box = col.box()
            box.label(text="Smoke Colour per Emitter", icon="COLOR")
            for o in emitters:
                row = box.row(align=True)
                row.prop(o, "sloppy_fire_dye", text=o.name)
                sub = row.row(align=True)
                sub.active = o.sloppy_fire_dye
                sub.prop(o, "sloppy_fire_dye_color", text="")
        col.separator()
        col.prop(s, "live_scene_lights")
        used, dropped = _scene_lamps(s, _box(dom, sim) @ Vector((0.5, 0.5, 0.5))) if sim else ([], [])
        sub = col.column()
        sub.active = s.live_scene_lights
        sub.prop(s, "live_scene_gain")
        if s.live_scene_lights:
            sub.label(text="Lit by: " + ", ".join(o.name for o in used) if used else "No visible lamp: the key light is used",
                      icon="LIGHT")
        if s.live_scene_lights and dropped:
            sub.label(text="Not used (only 4): " + ", ".join(dropped), icon="INFO")
        if not used:
            col.operator(SLOPPYFIRE_OT_live_render_sun.bl_idname, icon="LIGHT_SUN")
        col.prop(s, "live_relief")
        sub = col.column()
        sub.active = s.live_relief > 0.0 or s.live_cracks > 0.0
        sub.prop(s, "live_relief_size")
        for p in ("live_light_intensity", "live_shadow", "live_ambient", "live_edge_fade", "live_bottom_fade", "live_ray_quality", "live_pixelate"):
            col.prop(s, p)
        sub = col.column()
        sub.active = not used
        sub.prop(s, "live_light_dir")
        col.prop(s, "live_toon")
        col.separator()
        col.prop(s, "live_eevee_preview")
        sub = col.column()
        sub.active = s.live_eevee_preview
        sub.prop(s, "live_preview_rate")


class SLOPPYFIRE_PT_live_glow(_LiveSub, bpy.types.Panel):
    bl_label = "Inner Glow"
    bl_parent_id = "SLOPPYFIRE_PT_live_look"
    bl_options = set()

    def draw_header(self, context):
        self.layout.prop(active_settings(context), "live_glow", text="")

    def draw(self, context):
        s = active_settings(context)
        col = self.layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.active = s.live_glow
        for p in ("live_glow_strength", "live_glow_radius", "live_glow_detail"):
            col.prop(s, p)


class SLOPPYFIRE_PT_live_filters(_LiveSub, bpy.types.Panel):
    bl_label = "Volume Filters"
    bl_parent_id = "SLOPPYFIRE_PT_live_look"

    def draw(self, context):
        s = active_settings(context)
        self.props = ("live_filter_sharpen", "live_filter_sharpen_what", "live_filter_dilate", "live_filter_dilate_what",
                      "live_filter_motion_blur", "live_filter_modulation", "live_slice") + (
            ("live_slice_from", "live_slice_to", "live_slice_soft") if s.live_slice != "NONE" else ())
        super().draw(context)
        self.layout.label(text="Filters change what you see and bake, not the simulation", icon="INFO")


class SLOPPYFIRE_OT_live_frame(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_frame"
    bl_label = "Frame Fire"
    bl_description = "Bring the whole fire box into view"

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        dom = find_live_domain(context)
        pts = [dom.matrix_world @ Vector(c) for c in dom.bound_box]
        c = sum(pts, Vector()) / 8.0
        r = max((p - c).length for p in pts)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                r3 = area.spaces.active.region_3d
                r3.view_location = c
                r3.view_distance = r * 2.4
                area.tag_redraw()
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_apply_preset(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_apply_preset"
    bl_label = "Apply Preset"
    bl_description = "Set every setting to the preset picked in the list (and restart the fire)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        apply_preset(active_settings(context))
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_restore_preset(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_restore_preset"
    bl_label = "Reset to Preset"
    bl_description = "Set every setting back to the values of the preset in use (and restart the fire)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = active_settings(context)
        apply_preset(s, used_preset(s))
        return {"FINISHED"}


class SLOPPYFIRE_OT_live_psystem(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_psystem"
    bl_label = "Particle System"
    bl_description = "Add another particle system (up to 4 in all), or remove one"
    bl_options = {"REGISTER", "UNDO"}
    remove: bpy.props.IntProperty(default=-1, options={"SKIP_SAVE"})

    def execute(self, context):
        s = active_settings(context)
        coll = psystems_of(s)
        if self.remove >= 0:
            coll.remove(self.remove)
        elif len(coll) < 3:
            ps = coll.add()
            ps.live_particles = "ASH" if s.live_particles != "ASH" else "DEBRIS"
        _redraw()
        return {"FINISHED"}


class SLOPPYFIRE_PT_live_particles(_LiveSub, bpy.types.Panel):
    bl_label = "Particles"

    def draw(self, context):
        s = active_settings(context)
        _draw_particles(self.layout, s)
        for i, ps in enumerate(psystems_of(s)):
            box = self.layout.box()
            row = box.row()
            row.label(text=f"Particle System {i + 2}", icon="PARTICLES")
            row.operator(SLOPPYFIRE_OT_live_psystem.bl_idname, text="", icon="X", emboss=False).remove = i
            _draw_particles(box, ps)
        if len(psystems_of(s)) < 3:
            self.layout.operator(SLOPPYFIRE_OT_live_psystem.bl_idname, text="Add Particle System", icon="ADD")


class SLOPPYFIRE_PT_live_advanced(_LiveSub, bpy.types.Panel):
    bl_label = "Advanced"
    props = ("live_speed", "live_timeline_play", "live_play_timeline", "live_substeps", "live_pressure_solver", "live_pressure_cycles", "live_pressure_iterations", "live_half_precision",
             "live_adaptive", "live_bake_step",
             "live_bake_range",
             "live_bake_start", "live_bake_end", "live_loop", "live_loop_blend", "live_show_status", "live_box_gizmo", "live_box_symmetric")

    def draw_prop(self, context, layout, s, p):
        if p in ("live_bake_start", "live_bake_end") and not s.live_bake_range:
            layout = layout.column()
            layout.active = False
        if (p == "live_pressure_cycles") != (s.live_pressure_solver == "MULTIGRID") and p in ("live_pressure_cycles", "live_pressure_iterations"):
            return                                        # the setting of the other solver
        layout.prop(s, p)


LIVE_PROPS = dict(
    live_ramps=bpy.props.PointerProperty(type=bpy.types.NodeTree, name="Colour Ramps", options={"HIDDEN"},
                                         description="The node group with this fire's flame and smoke colour ramps"),
    live_resolution=bpy.props.IntProperty(name="Resolution", description="Voxels along the longest side (GPU). Restart to apply", default=128, min=16,
                                          soft_max=256),
    live_fine_smoke=bpy.props.BoolProperty(
        name="Fine Smoke", default=False, update=_restart_all,
        description="Smoke and fire at twice the Resolution; the flow (how the gas moves) stays at the Resolution. "
                    "Much sharper smoke and flames for a part of the cost of twice the Resolution. "
                    "The fire moves as at the Resolution"),
    live_fuel=bpy.props.FloatProperty(name="Fuel", default=1.0, min=0.0, soft_max=3.0),
    live_burn_rate=bpy.props.FloatProperty(name="Burn Rate", description="How fast the fuel burns", default=1.6, min=0.0, soft_max=6.0),
    live_buoyancy=bpy.props.FloatProperty(name="Buoyancy", description="How fast hot gas rises", default=12.0, min=0.0, soft_max=60.0),
    live_smoke_weight=bpy.props.FloatProperty(name="Weight",
                                              description="How fast thick smoke sinks. High with no Buoyancy: a heavy fluid that falls and pools, "
                                              "like ink in water or a liquid", default=2.0, min=0.0, soft_max=400.0),
    live_dissipation=bpy.props.FloatProperty(name="Dissipation", description="How fast smoke fades away (per second). Low: thick billows that pile up. "
                                             "High: only fresh smoke stays, thin and wispy", default=1.0, min=0.0, soft_max=3.0),
    live_drag=bpy.props.FloatProperty(name="Drag", description="Slows every motion down: thick, slow fluids like honey or mud. 0 = none",
                                      default=0.0, min=0.0, soft_max=10.0),
    live_vorticity=bpy.props.FloatProperty(name="Vorticity", description="Small swirls in the smoke", default=2.0, min=0.0, soft_max=20.0),
    live_vorticity_size=bpy.props.FloatProperty(
        name="Vorticity Size", default=1.0, min=0.0, soft_max=2.0,
        description="The size of the swirls that Vorticity and Flame Swirl strengthen, in 1/64 of the box's longest side "
                    "(like Shred Size and Turbulence Size). 1: the same swirls at any resolution. Higher: larger, lazier curls. "
                    "0: the smallest the grid holds (voxel-sized: grainy at a high resolution)"),
    live_flame_vorticity=bpy.props.FloatProperty(name="Flame Swirl", description="Extra swirls inside the flames", default=8.0, min=0.0, soft_max=30.0),
    live_smoke_vorticity=bpy.props.FloatProperty(
        name="Smoke Swirl", default=0.0, min=0.0, soft_max=30.0,
        description="Swirls only in smoke that has cooled down, at their own size (Smoke Swirl Size). Keeps a fireball round and smooth "
                    "(low Vorticity) while the smoke it leaves breaks up into a jagged, detailed cloud. 0: off"),
    live_smoke_vorticity_size=bpy.props.FloatProperty(
        name="Smoke Swirl Size", default=0.25, min=0.0, soft_max=2.0,
        description="The size of the Smoke Swirl eddies, like Vorticity Size. Small: fine, jagged detail in the cooled smoke"),
    live_shredding=bpy.props.FloatProperty(name="Shredding", default=0.0, min=0.0, soft_max=20.0,
                                           description="Tears the hot gas into ragged tongues with fast, small gusts (0: off)"),
    live_shred_heat=bpy.props.FloatProperty(name="Shred From Heat", default=0.3, min=0.0, soft_max=2.0,
                                            description="Shredding starts in gas this hot (0: all the gas)"),
    live_shred_width=bpy.props.FloatProperty(name="Shred Heat Range", default=0.5, min=0.0, soft_max=2.0,
                                             description="Over how much heat shredding grows from nothing to full"),
    live_shred_size=bpy.props.FloatProperty(name="Shred Size", default=2.0, min=0.2, soft_max=8.0,
                                            description="Size of the shredding gusts (small: fine, torn edges)"),
    live_cooling=bpy.props.FloatProperty(name="Cooling", description="How fast the gas cools: shorter flames", default=1.2, min=0.0, soft_max=6.0),
    live_smoke_amount=bpy.props.FloatProperty(name="Smoke Amount", description="How much smoke the fire makes", default=1.0, min=0.0, soft_max=4.0),
    live_brightness=bpy.props.FloatProperty(name="Brightness", default=0.6, min=0.0, soft_max=10.0),
    live_flame_source=bpy.props.EnumProperty(name="Flame Colour From", default="TEMPERATURE", items=(
        ("TEMPERATURE", "Temperature",
         "Hot gas at the base takes the top of the colour ramp, cooler gas higher up its red part. Flames hide what is behind them: separate tongues"),
        ("FLAME", "Flame", "Classic: colour from the flame amount, every flame along the view adds up (a brighter, solid sheet)"))),
    live_flame_life=bpy.props.FloatProperty(name="Flame Life", default=0.3, min=0.02, soft_max=2.0, unit="TIME_ABSOLUTE",
                                            description="How long a flame keeps glowing after its fuel has burnt: longer gives taller tongues"),
    live_white_core=bpy.props.FloatProperty(name="White Core", default=0.3, min=0.0, max=1.0,
                                            description="How white the brightest flames turn. 0 keeps the flame colour even in the hottest parts, 1 burns them out to white"),
    live_smoke_density=bpy.props.FloatProperty(name="Smoke Density", default=0.5, min=0.0, soft_max=5.0),
    live_smoke_color=bpy.props.FloatVectorProperty(name="Smoke Color", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.42, 0.41, 0.4)),
    live_shadow=bpy.props.FloatProperty(name="Shadow", description="Smoke shades itself from the light (viewport). 0 = flat, no shadows",
                                        default=1.5, min=0.0, soft_max=8.0),
    live_ambient=bpy.props.FloatProperty(name="Ambient", description="Light inside the shadows (viewport)", default=0.12, min=0.0, max=1.0,
                                         subtype="FACTOR"),
    live_look=bpy.props.EnumProperty(name="Look", description="Lighting and colours of the fire (viewport; the bake material follows the colours)",
                                     items=_look_items, default=0, update=_look_update),
    live_flame_mode=bpy.props.EnumProperty(name="Flame Coloring", items=[("COLOR", "Color", "One flame colour, darker where cooler"),
                                           ("RAMP", "Ramp", "Colour the flames by their heat with a colour ramp")],
                                           default="COLOR", update=_ensure_ramps),
    live_ramp_start=bpy.props.FloatProperty(name="Ramp Start", description="Heat at the left end of the flame ramp", default=0.1, min=0.0, max=1.0),
    live_ramp_end=bpy.props.FloatProperty(name="Ramp End", description="Heat at the right end of the flame ramp", default=1.0, min=0.0, max=1.0),
    live_smoke_mode=bpy.props.EnumProperty(name="Smoke Coloring", items=[("FLAT", "Flat", "One smoke colour"),
                                           ("TEMPERATURE", "Temperature", "Colour the smoke by its heat with a colour ramp. The ramp's alpha "
                                            "sets the opacity: e.g. hot steam clear, cooled steam white"),
                                           ("DENSITY", "Density", "Colour the smoke by its thickness with a colour ramp. The ramp's alpha "
                                            "sets the opacity: e.g. thin wisps gone, dense cores solid")],
                                           default="FLAT", update=_ensure_ramps),
    live_flame_ramp_curve=bpy.props.FloatProperty(
        name="Flame Curve", default=0.0, min=-1.0, max=1.0,
        description="Bends the flame colours (the ramp, or the Flame Color gradient). 0: straight. Above 0: more of the fire takes the hot "
                    "colours (fuller, brighter flames). Below 0: more takes the cool, dark ones (only the hottest core bright)"),
    live_smoke_ramp_curve=bpy.props.FloatProperty(
        name="Ramp Curve", default=0.0, min=-1.0, max=1.0,
        description="Bends the smoke ramp. 0: straight. Above 0: thin (or cool) smoke moves along the ramp sooner: more of the ramp's "
                    "colours and alpha in the common, thin smoke. Below 0: only the densest (or hottest) smoke reaches the right end"),
    live_smoke_ramp_end=bpy.props.FloatProperty(
        name="Density Range", default=1.0, min=0.005, max=4.0, soft_max=1.0, precision=3, step=1,
        description="The density that counts as fully dense: the right end of the smoke ramp (Density coloring) and the measure of "
                    "'thin' for Density Contrast. The eyedropper next to it measures it from the smoke. Fire smoke is thin "
                    "(often below 0.1); clouds and thick smoke reach about 1"),
    live_relief=bpy.props.FloatProperty(
        name="Relief", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="Makes the shape of the smoke easier to see: the tops of the billows get more light, the creases between them less "
                    "(viewport and sprites)"),
    live_relief_size=bpy.props.FloatProperty(
        name="Relief Size", default=6.0, min=1.0, soft_max=12.0,
        description="The size of the billows that Relief and Glowing Cracks look for, in voxels at Mid quality"),
    live_cracks=bpy.props.FloatProperty(
        name="Glowing Cracks", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="The fire glows in the creases between the billows, and their tops get a dark crust (viewport and sprites)"),
    live_glow=bpy.props.BoolProperty(name="Inner Glow", description="The fire lights its smoke from inside", default=True),
    live_glow_strength=bpy.props.FloatProperty(name="Strength", description="How brightly the fire lights its smoke", default=1.0, min=0.0,
                                               soft_max=5.0),
    live_glow_radius=bpy.props.FloatProperty(name="Radius", description="How far the fire's light reaches, in voxels at Mid quality",
                                             default=6.0, min=1.0, soft_max=20.0),
    live_glow_detail=bpy.props.FloatProperty(name="Detail", description="0: a soft glow around the fire. 1: only the hot smoke itself glows",
                                             default=0.3, min=0.0, max=1.0, subtype="FACTOR"),
    live_fit_path=bpy.props.BoolProperty(
        name="Fit Domain To Path", default=False,
        description="Restart sizes the box around the emitters at every frame of the scene, so it covers their whole animated path "
                    "(instead of moving with them)"),
    live_follow=bpy.props.BoolProperty(
        name="Follow Emitters", default=False,
        description=("The box moves along with its emitters (a meteor, a rocket, a running torch): the smoke stays where it was "
                     "made and trails behind. Kept in the bake")),
    live_density_contrast=bpy.props.FloatProperty(
        name="Density Contrast", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="Thin smoke fades away and dense smoke stays: crisper, more defined smoke surfaces. 'Thin' is measured "
                    "against Density Range: lower that for thin fire smoke, or the contrast hides all of it"),
    live_emission_mask=bpy.props.EnumProperty(
        name="Emission Mask", default="NONE",
        items=[("NONE", "None", "The fire glows everywhere it is"), ("DENSITY", "Density", "Glow only where the smoke is dense"),
               ("TEMPERATURE", "Temperature", "Glow only where it is hot"), ("FLAME", "Flame", "Glow only where fuel burns")],
        description="Limit the glow of the fire to parts of the volume"),
    live_emission_mask_amount=bpy.props.FloatProperty(name="Mask Amount", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                                      description="How strongly the Emission Mask limits the glow"),
    live_transmit=bpy.props.FloatProperty(
        name="Transmitted Light", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="Light that passes through thick smoke takes on the Transmitted Colour (like a sunset through smoke)"),
    live_transmit_color=bpy.props.FloatVectorProperty(name="Transmitted Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                                      default=(1.0, 0.45, 0.15), description="The colour light takes on deep in the smoke"),
    live_filter_sharpen=bpy.props.FloatProperty(name="Sharpen", default=0.0, soft_min=-1.0, soft_max=1.0,
                                                description="Crisper detail. Negative values blur. A filter: the simulation itself doesn't change"),
    live_filter_dilate=bpy.props.IntProperty(name="Dilate", default=0, min=-4, max=4,
                                             description="Grow the smoke and fire by this many voxels. Negative values erode (thin) them"),
    live_filter_sharpen_what=bpy.props.EnumProperty(name="Sharpen What", items=FILTER_WHAT, default="ALL",
                                                    description="The fields Sharpen acts on"),
    live_filter_dilate_what=bpy.props.EnumProperty(name="Dilate What", items=FILTER_WHAT, default="ALL",
                                                   description="The fields Dilate acts on"),
    live_filter_motion_blur=bpy.props.FloatProperty(name="Motion Blur", default=0.0, min=0.0, max=4.0,
                                                    description="Smear smoke and fire along their motion over this many frames of shutter "
                                                                "(shown live and baked; for renders the velocity grid gives real motion blur too)"),
    live_filter_modulation=bpy.props.FloatProperty(name="Hot Smoke Thins", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                                                   description="Post modulation: smoke thins out where it is hot, so flames show through"),
    live_slice=bpy.props.EnumProperty(name="Slice", default="NONE",
                                      items=[("NONE", "None", "Show the whole volume"), ("X", "X", "Keep a band along X"),
                                             ("Y", "Y", "Keep a band along Y"), ("Z", "Z", "Keep a band along Z")],
                                      description="Keep only a band of the volume: a cut-away look"),
    live_slice_from=bpy.props.FloatProperty(name="From", default=0.4, min=0.0, max=1.0, subtype="FACTOR"),
    live_slice_to=bpy.props.FloatProperty(name="To", default=0.6, min=0.0, max=1.0, subtype="FACTOR"),
    live_slice_soft=bpy.props.FloatProperty(name="Softness", default=0.02, min=0.0, max=0.5, subtype="FACTOR"),
    live_box_gizmo=bpy.props.BoolProperty(name="Box Handles", default=True, update=lambda self, context: _redraw(),
                                          description="Handles on the faces of the selected fire's box: drag one to move that side of the box"),
    live_seed=bpy.props.IntProperty(name="Seed", default=0, min=0, max=9999, update=_set_seed,
                                    description="Another number gives another fire with the same settings: other flames, gusts, bursts and sparks. "
                                                "The same number gives the same fire again. 0: as the preset made it"),
    live_emit_noise=bpy.props.FloatProperty(name="Emission Noise", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                            description="The emitter gives off fuel in moving patches: a flickering fire. 0: the same everywhere, all the time"),
    live_emit_noise_size=bpy.props.FloatProperty(name="Noise Size", default=1.0, min=0.05, soft_max=5.0,
                                                 description="Size of the emission patches (1 = as before, larger: bigger tongues of fire)"),
    live_emit_noise_speed=bpy.props.FloatProperty(name="Noise Speed", default=1.0, min=0.0, soft_max=5.0,
                                                  description="How fast the emission patches move (0: they stand still)"),
    live_field_collection=bpy.props.PointerProperty(name="Field Collection", type=bpy.types.Collection,
                                                    description="Only the force fields in this collection move the fire. Empty: every Wind, Vortex, Force, "
                                                                "Turbulence and Drag field in the scene"),
    live_timeline_play=bpy.props.BoolProperty(name="Play With Timeline", default=True,
                                              description="Playing the timeline plays all live fires, one step per frame, and pausing it pauses them. "
                                                          "Back at the first frame they start again. Play in the panel runs only the selected fire"),
    live_play_timeline=bpy.props.BoolProperty(name="Move Timeline", default=True,
                                              description="When a fire is played with Play in the panel, move the timeline along with it: animated settings, "
                                                          "emitters, Geometry Nodes simulation zones and Scene Time follow the fire. Restart goes back to the first frame"),
    live_box_symmetric=bpy.props.BoolProperty(name="Symmetric", default=True,
                                              description="Dragging an X or Y handle moves the opposite side too: the box grows around its centre. The top and bottom always move alone"),
    live_show_status=bpy.props.BoolProperty(name="Status Line", default=True, update=lambda self, context: _redraw(),
                                            description="Show at the bottom left of the 3D View whether the live fire plays (Esc pauses it)"),
    live_show_bake=bpy.props.BoolProperty(name="Baked Playback", default=True, update=_set_show_bake,
                                          description="Play the bake in the viewport with the live renderer: look changes show at once, "
                                                      "scrub the timeline both ways. Off: Blender's own volume display"),
    live_loop=bpy.props.BoolProperty(name="Seamless Loop", default=False,
                                     description="The bake loops: it simulates a little past the last frame and blends that into the first "
                                                 "frames, so the last frame flows into the first (game effects, backgrounds). Only the bake loops"),
    live_loop_blend=bpy.props.IntProperty(name="Loop Blend", default=24, min=2, soft_max=96,
                                          description="Frames over which the end blends into the start. Longer: a softer, less visible seam"),
    live_bake_step=bpy.props.IntProperty(name="Frame Step", default=1, min=1, soft_max=8,
                                         description="Write a VDB only every this many frames; the frames between hold the last one "
                                                     "(saves disk space for slow smoke). The simulation still runs every frame"),
    live_bake_range=bpy.props.BoolProperty(name="Custom Range", default=False,
                                           description="Write only the frames from Start to End. The fire still starts at the scene's first "
                                                       "frame, so it is already burning at Start. Off: the scene's frame range"),
    live_bake_start=bpy.props.IntProperty(name="Start", default=1, min=0,
                                          description="The first frame the bake writes (not before the scene's first frame)"),
    live_bake_end=bpy.props.IntProperty(name="End", default=250, min=0, description="The last frame the bake writes"),
    live_pixelate=bpy.props.IntProperty(name="Pixelate", default=0, min=0, max=32,
                                        description="Draw the fire in blocks of this many pixels: a retro, pixel-art look (viewport and sprites). 0 = off"),
    live_ray_quality=bpy.props.FloatProperty(name="Ray Quality", default=1.0, min=0.25, max=4.0,
                                             description="Samples along each ray through the fire: higher is smoother and slower (viewport and sprites)"),
    live_edge_fade=bpy.props.FloatProperty(
        name="Edge Fade", default=0.0, min=0.0, max=0.5, subtype="FACTOR",
        description="Smoke and fire fade out near the sides and the top of the domain, so they never end in a hard straight edge "
                    "(part of the box size). Kept in the bake"),
    live_bottom_fade=bpy.props.FloatProperty(
        name="Bottom Fade", default=0.0, min=0.0, max=0.5, subtype="FACTOR",
        description="Smoke and fire fade out towards the floor of the domain (part of the box height), so a fire that starts below "
                    "it or a wall of smoke has no hard edge at the bottom. Kept in the bake"),
    live_scene_lights=bpy.props.BoolProperty(
        name="Scene Lights", default=True,
        description=("The up to 4 strongest visible lamps of the scene light the smoke in the viewport: their colour, strength, "
                     "distance, spot cone and shadows. Off, or with no lamp: the Light Direction key light")),
    live_scene_gain=bpy.props.FloatProperty(name="Scene Light Gain", description="Strength of the scene's lamps on the smoke (viewport)",
                                            default=1.0, min=0.0, soft_max=10.0),
    live_eevee_preview=bpy.props.BoolProperty(
        name="EEVEE Preview", default=False,
        description=("In Material Preview and Rendered shading, show the running fire as a Volume with the bake's material, "
                     "lit by the scene's lamps (colour, strength, shadows). Solid shading keeps the fast GPU drawing")),
    live_preview_rate=bpy.props.FloatProperty(name="Preview Rate", description="Updates of the EEVEE preview per second",
                                              default=10.0, min=1.0, max=30.0),
    live_light_intensity=bpy.props.FloatProperty(name="Light Intensity", description="How bright the light on the smoke is (viewport)",
                                                 default=1.0, min=0.0, soft_max=3.0),
    live_toon=bpy.props.IntProperty(name="Toon Steps", description="Light in a few flat bands, like a cartoon (viewport). 0 = off",
                                    default=0, min=0, max=8),
    live_light_dir=bpy.props.FloatVectorProperty(name="Light Direction", subtype="DIRECTION", size=3, default=(0.45, -0.55, 0.7),
                                                 description="Where the key light comes from (viewport) when no scene lamp lights the smoke"),
    live_expansion=bpy.props.FloatProperty(name="Expansion", description="Burning gas pushes outwards: a fireball. 0 for normal fire", default=0.0, min=0.0,
                                           soft_max=12.0),
    live_bursts=bpy.props.IntProperty(name="Bursts", default=1, min=1, soft_max=12,
                                      description="With Emit For: how many times the emitters go off (a chain of explosions, a cook-off)"),
    live_burst_gap=bpy.props.FloatProperty(name="Burst Gap", default=0.6, min=0.0, soft_max=3.0, subtype="TIME_ABSOLUTE", unit="TIME_ABSOLUTE",
                                           description="Seconds from one burst to the next"),
    live_burst_random=bpy.props.FloatProperty(name="Burst Random", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                              description="Each burst a little earlier or later, stronger or weaker"),
    live_emit_duration=bpy.props.FloatProperty(name="Emit For", description="Seconds the emitter gives off fuel. 0 = all the time; short for an explosion",
                                               default=0.0, min=0.0, soft_max=5.0, subtype="TIME_ABSOLUTE", unit="TIME_ABSOLUTE"),
    live_flame_color=bpy.props.FloatVectorProperty(name="Flame Color", subtype="COLOR", size=3, default=(1.0, 0.38, 0.05), min=0.0, max=1.0),
    live_preset_category=bpy.props.EnumProperty(name="Category", items=CATEGORIES, default="FIRE", update=_set_category,
                                                description="Kind of effect"),
    live_preset=bpy.props.EnumProperty(name="Preset", items=_preset_items, update=_pick_preset,
                                       description="The preset to apply (the check mark), compare or mix with. With a fire in the "
                                                   "scene, picking one does not change the settings yet"),
    live_preset_used=bpy.props.StringProperty(name="Preset in Use", options={"HIDDEN"},
                                              description="The preset the settings came from (the last one applied)"),
    live_emit_from=bpy.props.EnumProperty(name="Emit From", items=[("SURFACE", "Surface", "Fuel comes off the surface of the mesh"),
                                          ("VOLUME", "Volume", "Fuel comes from the whole inside of the mesh (needs a closed mesh)")],
                                          default="SURFACE", description="Where the fuel comes from"),
    live_adaptive=bpy.props.BoolProperty(name="Adaptive Height", default=True,
                                         description="Simulate only the part of the box that holds fire or smoke (from the floor up, with a margin). "
                                                     "Faster while the smoke has not reached the top; the result is nearly the same. "
                                                     "Large grids (Fine Smoke, or a high Resolution) also skip the empty space around the smoke. "
                                                     "Not used with Follow Emitters or Closed Top"),
    live_closed_sides=bpy.props.BoolProperty(name="Closed Sides", default=False,
                                             description="The four sides of the box are walls: smoke piles up against them instead of leaving"),
    live_fire_size_lock=bpy.props.BoolProperty(
        name="Lock Fire Size", default=False, update=_lock_fire_size,
        description="Off: sizes and forces are relative to the box, so scaling the box scales the fire with it. On: the fire keeps the size "
                    "it has now. Make the box bigger and only the room around the fire grows (with more voxels: the detail stays)"),
    live_fire_size=bpy.props.FloatProperty(
        name="Fire Size", default=2.0, min=0.01, soft_max=100.0, unit="LENGTH", update=_restart_all,
        description="The length that sizes and forces are measured against (the longest side of the box when Lock Fire Size was "
                    "switched on). Larger: a bigger, faster fire in the same box"),
    live_closed_top=bpy.props.BoolProperty(name="Closed Top", default=False,
                                           description="The top of the box is a ceiling: smoke gathers under it and spreads sideways"),
    live_solid_emitter=bpy.props.BoolProperty(name="Solid Emitters", default=False,
                                              description="The emitters are solid: the air flows around them and the fuel comes from a thin layer "
                                                          "on the outside. Smoke from a hot ball then meets above it and narrows as it speeds up. "
                                                          "Needs closed meshes"),
    live_wind=bpy.props.FloatVectorProperty(name="Wind", description="Air movement in metres per second", subtype="VELOCITY", size=3,
                                            default=(0.0, 0.0, 0.0), soft_min=-20.0, soft_max=20.0),
    live_turbulence=bpy.props.FloatProperty(name="Turbulence", description="Random gusts that break up flames and smoke", default=0.0, min=0.0, soft_max=10.0),
    live_turbulence_size=bpy.props.FloatProperty(name="Turbulence Size", description="Size of the gusts, in voxels at Mid quality", default=8.0, min=1.0,
                                                 soft_max=40.0),
    live_jet_rotate=bpy.props.BoolProperty(name="Jet Follows Rotation", default=False,
                                           description="The Jet is in the emitter's own axes: rotate the emitter to aim it (a flamethrower, a turning nozzle). "
                                                       "With several emitters the first one aims the jet"),
    live_jet=bpy.props.FloatVectorProperty(name="Jet",
                                           description="Fuel leaves the emitter with this velocity (metres per second): a burner, rocket or flamethrower. 0 = rises by itself",
                                           subtype="VELOCITY", size=3, default=(0.0, 0.0, 0.0), soft_min=-40.0, soft_max=40.0),
    live_particles=bpy.props.EnumProperty(name="Particles", items=[("NONE", "None", "No particles"), ("SPARKS", "Sparks", "Fast sparks that fall with gravity"),
                                          ("EMBERS", "Embers", "Glowing bits that drift with the hot air and flutter"),
                                          ("ASH", "Ash", "Grey flakes that float up with the smoke and drift down slowly"),
                                          ("DEBRIS", "Debris", "Dark chunks thrown out fast that fall and bounce (explosions)")], default="NONE",
                                          update=_set_particle_kind, description="Sparks or embers thrown off by the fire (picking one sets the values below)"),
    live_particle_rate=bpy.props.FloatProperty(name="Rate", description="New particles per second (a burst: also only while Emit For lasts)", default=150.0,
                                               min=0.0, soft_max=10000.0),
    live_particle_speed=bpy.props.FloatProperty(name="Speed", description="Launch speed, metres per second", default=4.0, min=0.0, soft_max=30.0),
    live_particle_life=bpy.props.FloatProperty(name="Life", description="Seconds a particle glows", default=1.2, min=0.05, soft_max=8.0),
    live_particle_follow=bpy.props.FloatProperty(name="Follow Flow", description="How strongly the hot air carries the particles", default=0.8, min=0.0,
                                                 soft_max=10.0),
    live_particle_gravity=bpy.props.FloatProperty(name="Gravity", description="Pull down, metres per second squared", default=9.8, soft_min=-5.0,
                                                  soft_max=20.0),
    live_particle_flutter=bpy.props.FloatProperty(name="Flutter", description="Random wobble (embers)", default=0.0, min=0.0, soft_max=10.0),
    live_particle_brightness=bpy.props.FloatProperty(name="Glow", default=1.0, min=0.0, soft_max=5.0,
                                                     description="How bright sparks and embers glow (ash and debris: how light they are)"),
    live_particle_trail_smoke=bpy.props.FloatProperty(name="Smoke Trail", default=0.0, min=0.0, soft_max=4.0,
                                                      description="Each particle leaves a thin line of smoke (0: none). Costs a little speed"),
    live_particle_trail_heat=bpy.props.FloatProperty(name="Heat Trail", default=0.0, min=0.0, soft_max=1.0,
                                                     description="Each particle heats the air it passes: it rises and glows a little (0: none)"),
    live_particle_trail_fuel=bpy.props.FloatProperty(name="Fuel Trail", default=0.0, min=0.0, soft_max=4.0,
                                                     description="Each particle leaves burning fuel: fire and smoke along its path, like burning debris (0: none)"),
    live_particle_impact_sparks=bpy.props.FloatProperty(name="Impact Sparks", default=0.0, min=0.0, max=8.0,
                                                        description="A particle that hits the ground or a collider throws this many new ones (on average). "
                                                                    "They are slower and live shorter. 0: none"),
    live_particle_impact_scatter=bpy.props.FloatProperty(name="Impact Scatter", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                                         description="Speed of the new particles, as a part of the speed of the hit"),
    live_particle_impact_smoke=bpy.props.FloatProperty(name="Impact Smoke", default=0.0, min=0.0, soft_max=2.0,
                                                       description="A puff of smoke where a particle hits (0: none)"),
    live_particle_impact_fire=bpy.props.FloatProperty(name="Impact Fire", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                                                      description="A small flame where a particle hits (0: none)"),
    live_particle_impact_speed=bpy.props.FloatProperty(name="Min Impact Speed", default=1.0, min=0.0, soft_max=10.0, unit="VELOCITY",
                                                       description="Slower hits leave nothing: particles that only roll or settle do not count"),
    live_particle_spread=bpy.props.FloatProperty(name="Spread", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                                 description="Directions the particles are born with: 0 = straight up, 1 = every way"),
    live_particle_start_flow=bpy.props.FloatProperty(name="Start With Flow", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                                     description="How much of the gas speed where a particle is born it starts with"),
    live_particle_ground=bpy.props.EnumProperty(name="Ground", default="BOX", items=[
        ("BOX", "Box Floor", "The particles bounce on the floor of the box"),
        ("HEIGHT", "At Height", "The particles bounce on a ground at Ground Height (world Z)"),
        ("NONE", "None", "No ground: the particles fall through")], description="Where the particles hit the ground"),
    live_particle_ground_height=bpy.props.FloatProperty(name="Ground Height", default=0.0, subtype="DISTANCE", unit="LENGTH",
                                                        description="World height of the ground the particles bounce on"),
    live_particle_collide=bpy.props.BoolProperty(name="Collide", default=True, description="The particles bounce off colliders"),
    live_particle_die=bpy.props.BoolProperty(name="Die On Hit", default=False, description="A particle dies when it hits the ground or a collider"),
    live_particle_color_mode=bpy.props.EnumProperty(name="Colour", default="KIND", items=[
        ("KIND", "Kind", "The colour of the kind: glowing sparks and embers, grey ash, dark debris"),
        ("CUSTOM", "Over Life", "From Start Colour when born to End Colour when it dies")], description="The colour of the particles"),
    live_particle_color=bpy.props.FloatVectorProperty(name="Start Colour", subtype="COLOR", size=3, min=0.0, soft_max=1.0, default=(1.0, 0.85, 0.5),
                                                      description="Colour of a particle when it is born"),
    live_particle_color_end=bpy.props.FloatVectorProperty(name="End Colour", subtype="COLOR", size=3, min=0.0, soft_max=1.0, default=(1.0, 0.2, 0.02),
                                                          description="Colour of a particle when it dies"),
    live_particle_style=bpy.props.EnumProperty(name="Style", default="STREAK", items=[
        ("STREAK", "Streaks", "Short lines along the motion"), ("DOT", "Dots", "Round dots, sized by Render Size")],
        description="How the particles are drawn in the viewport (the render always uses round points)"),
    live_particle_size_random=bpy.props.FloatProperty(name="Size Random", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                                                      description="Some particles are smaller, down to (1 - this) x Render Size"),
    live_particle_size_end=bpy.props.FloatProperty(name="Size At End", default=1.0, min=0.0, soft_max=3.0,
                                                   description="Size when the particle dies, x Render Size (it changes over its life)"),
    live_particle_bounce=bpy.props.FloatProperty(name="Bounce", default=0.35, min=0.0, max=1.0, subtype="FACTOR",
                                                 description="How much speed a particle keeps when it bounces off the ground or a collider"),
    live_particle_friction=bpy.props.FloatProperty(name="Friction", default=0.3, min=0.0, max=1.0, subtype="FACTOR",
                                                   description="How much sliding speed a particle loses on the ground or a collider"),
    live_particle_streak=bpy.props.FloatProperty(name="Streak", description="Viewport: length of the trail, in seconds of motion", default=0.04, min=0.0,
                                                 soft_max=0.2),
    live_particle_size=bpy.props.FloatProperty(name="Render Size", description="Radius of the baked particles, in metres", default=0.008, min=0.0005,
                                               soft_max=0.05,
                                               subtype="DISTANCE", unit="LENGTH"),
    live_width=bpy.props.FloatProperty(name="Domain Width", description="Room beside the emitters, in emitter sizes. Restart to apply",
                                       default=1.5, min=0.2, soft_max=6.0),
    live_height=bpy.props.FloatProperty(name="Domain Height", description="Room above the emitters, in emitter sizes. Restart to apply",
                                        default=4.0, min=0.5, soft_max=12.0),
    live_follow_object=bpy.props.PointerProperty(name="Follow Object", type=bpy.types.Object,
                                                 description="With Follow Emitters: the box follows this object (animated, parented or "
                                                             "constrained) instead of the emitters. Empty: the emitters"),
    live_limiter=bpy.props.EnumProperty(name="Limiter", items=[
        ("CLAMP", "Clamp", "Cut the sharpening where it would make new highs or lows: crisp detail"),
        ("REVERT", "Revert", "Where the sharpening overshoots, keep the plain value there: smoother, fewer specks")],
        default="CLAMP", description="How the Sharpness correction is kept in bounds"),
    live_flow_detail=bpy.props.FloatProperty(
        name="Flow Detail", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="Keeps the small eddies of the flow itself (MacCormack advection of the velocity): busier, finer curls instead of big "
                    "round shapes. A little slower, and one more grid of memory. 0 = off"),
    live_sharpness=bpy.props.FloatProperty(name="Sharpness", description="Keeps small detail in flames and smoke (MacCormack advection). 0 = softer, cheaper",
                                           default=1.0, min=0.0, max=1.0, subtype="FACTOR"),
    live_quality=bpy.props.EnumProperty(name="Quality", items=[("DRAFT", "Draft", "64 voxels"), ("MID", "Mid", "128 voxels"),
                                        ("HIGH", "High", "192 voxels"), ("ULTRA", "Ultra", "256 voxels")], default="MID", update=_set_quality,
                                        description="Grid resolution along the longest side of the domain"),
    live_speed=bpy.props.FloatProperty(name="Speed", description="Simulation time per step: 1 = real time at 24 fps", default=1.0, min=0.05, soft_max=3.0),
    live_substeps=bpy.props.IntProperty(name="Substeps", description="Steps per update: more is stabler and slower", default=4, min=1, max=8),
    live_half_precision=bpy.props.BoolProperty(
        name="Half Precision", default=True,
        description="16 bit numbers for the in-between results of each step (not for the flow, the smoke or the pressure). "
                    "About 13% faster and a quarter less GPU memory on big grids; the fire changes by 1-2%"),
    live_pressure_solver=bpy.props.EnumProperty(
        name="Pressure Solver", default="MULTIGRID",
        items=(("MULTIGRID", "Multigrid", "Solves the pressure on the grid and on smaller copies of it: accurate at any resolution, so a fire "
                                          "looks nearly the same at Mid and Ultra. Faster than Jacobi on big grids"),
               ("JACOBI", "Jacobi", "The solver of Sloppy Fire 0.5 and older. Fewer iterations leave the flow less exact: a livelier fire that "
                                    "gets taller and faster at high resolutions"))),
    live_pressure_cycles=bpy.props.IntProperty(name="Pressure Cycles", default=2, min=1, max=6,
                                               description="Multigrid cycles per step. 2 is nearly exact; 1 is faster and a little looser"),
    live_pressure_iterations=bpy.props.IntProperty(name="Pressure Iterations", description="More keeps the flow tighter, costs speed", default=30, min=4,
                                                   max=200),
)

PARTICLE_PROPS = ("live_particles", "live_particle_rate", "live_particle_speed", "live_particle_life", "live_particle_spread", "live_particle_start_flow",
                  "live_particle_follow", "live_particle_gravity", "live_particle_flutter",
                  "live_particle_ground", "live_particle_ground_height", "live_particle_collide", "live_particle_bounce", "live_particle_friction",
                  "live_particle_die",
                  "live_particle_trail_smoke", "live_particle_trail_heat", "live_particle_trail_fuel",
                  "live_particle_impact_sparks", "live_particle_impact_scatter", "live_particle_impact_smoke", "live_particle_impact_fire",
                  "live_particle_impact_speed",
                  "live_particle_style", "live_particle_color_mode", "live_particle_color", "live_particle_color_end", "live_particle_brightness",
                  "live_particle_streak", "live_particle_size", "live_particle_size_random", "live_particle_size_end")
def _emit_on(s, t):
    """How strongly the emitters give off fuel at fire time t: 1 all the time without Emit For; with it, Bursts bursts of
    Emit For seconds, Burst Gap apart. Burst Random moves each burst in time and makes it stronger or weaker (the same every run with the same Seed)"""
    d = s.live_emit_duration
    if d <= 0.0:
        return 1.0
    gap, rnd = max(s.live_burst_gap, d), s.live_burst_random
    for k in range(max(1, s.live_bursts)):
        h = math.sin((k + 1 + s.live_seed * 7) * 12.9898) * 43758.5453
        r1, r2 = h - math.floor(h), (h * 7.31) - math.floor(h * 7.31)
        start = k * gap + (0.0 if k == 0 else (r1 - 0.5) * gap * rnd)
        if start <= t < start + d:
            return 1.0 if k == 0 else max(0.1, 1.0 + (r2 - 0.5) * 1.6 * rnd)
    return 0.0


def _trails(ps):
    """does this particle system leave anything in the simulation"""
    return ps.live_particles != "NONE" and (ps.live_particle_trail_smoke > 0.0 or ps.live_particle_trail_heat > 0.0 or ps.live_particle_trail_fuel > 0.0
                                           or ps.live_particle_impact_smoke > 0.0 or ps.live_particle_impact_fire > 0.0)


PARTICLE_GROUPS = (("Spawn", ("live_particle_rate", "live_particle_speed", "live_particle_life", "live_particle_spread", "live_particle_start_flow")),
                   ("Motion", ("live_particle_follow", "live_particle_gravity", "live_particle_flutter")),
                   ("Collision", ("live_particle_ground", "live_particle_ground_height", "live_particle_collide", "live_particle_bounce",
                                  "live_particle_friction",
                                  "live_particle_die")),
                   ("Trail", ("live_particle_trail_smoke", "live_particle_trail_heat", "live_particle_trail_fuel")),
                   ("Impact", ("live_particle_impact_sparks", "live_particle_impact_scatter", "live_particle_impact_smoke", "live_particle_impact_fire",
                               "live_particle_impact_speed")),
                   ("Look", ("live_particle_style", "live_particle_color_mode", "live_particle_color", "live_particle_color_end", "live_particle_brightness",
                             "live_particle_streak", "live_particle_size", "live_particle_size_random", "live_particle_size_end")))


def _draw_particles(layout, ps):
    """The settings of one particle system, in groups; settings that do nothing now are greyed out"""
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(ps, "live_particles")
    if ps.live_particles == "NONE":
        return
    off = {"live_particle_ground_height": ps.live_particle_ground != "HEIGHT",
           "live_particle_color": ps.live_particle_color_mode != "CUSTOM", "live_particle_color_end": ps.live_particle_color_mode != "CUSTOM",
           "live_particle_streak": ps.live_particle_style != "STREAK"}
    for title, props in PARTICLE_GROUPS:
        col.label(text=title)
        for p in props:
            row = col.row()
            row.active = not off.get(p, False)
            row.prop(ps, p)
# an extra particle system: the same settings (and names) as the main one, so one code path serves both
SloppyFireParticles = type("SloppyFireParticles", (bpy.types.PropertyGroup,), {"__annotations__": {k: LIVE_PROPS[k] for k in PARTICLE_PROPS}})

classes = (SloppyFireForce, SloppyFireEmitter, SLOPPYFIRE_GGT_domain_box, SLOPPYFIRE_OT_live_add_force, SLOPPYFIRE_OT_live_add_field,
           SLOPPYFIRE_OT_live_emitter_nodes, SLOPPYFIRE_OT_live_variation, SLOPPYFIRE_PT_force, SLOPPYFIRE_OT_live_start, SLOPPYFIRE_OT_live_play, SLOPPYFIRE_OT_live_step,
           SLOPPYFIRE_OT_live_render_sun, SLOPPYFIRE_OT_live_fit_box, SLOPPYFIRE_OT_live_measure_density, SLOPPYFIRE_OT_live_pause_all, SLOPPYFIRE_OT_live_reset, SLOPPYFIRE_OT_live_remove,
           SLOPPYFIRE_OT_live_bake, SLOPPYFIRE_OT_live_emitters,
           SLOPPYFIRE_OT_live_colliders, SLOPPYFIRE_PT_live, SLOPPYFIRE_PT_live_sim, SLOPPYFIRE_PT_live_forces, SLOPPYFIRE_PT_live_look, SLOPPYFIRE_PT_live_glow,
           SLOPPYFIRE_PT_live_filters, SLOPPYFIRE_OT_live_psystem, SLOPPYFIRE_OT_live_restore_preset, SLOPPYFIRE_OT_live_apply_preset, SLOPPYFIRE_OT_live_frame, SLOPPYFIRE_PT_live_particles,
           SLOPPYFIRE_PT_live_advanced, SLOPPYFIRE_OT_ramp_preset_apply, SLOPPYFIRE_OT_ramp_preset_save, SLOPPYFIRE_OT_ramp_preset_delete,
           SLOPPYFIRE_PT_ramp_presets_flame, SLOPPYFIRE_PT_ramp_presets_smoke)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    _PREVIEWS["pc"] = bpy.utils.previews.new()
    _PREVIEWS["ramps"] = bpy.utils.previews.new()
    _PRESET_ITEMS.clear()
    _migrate_ramps()
    bpy.types.Object.sloppy_fire_force = bpy.props.PointerProperty(type=SloppyFireForce)
    bpy.types.Object.sloppy_fire_emitter = bpy.props.PointerProperty(type=SloppyFireEmitter)
    bpy.utils.register_class(SloppyFireParticles)
    bpy.types.Scene.sloppy_fire_psystems = bpy.props.CollectionProperty(type=SloppyFireParticles)
    bpy.types.Object.sloppy_fire_psystems = bpy.props.CollectionProperty(type=SloppyFireParticles)   # a fire's own
    bpy.types.Object.sloppy_fire_dye = bpy.props.BoolProperty(
        name="Own Smoke Colour", description="This emitter gives its smoke its own colour (Sloppy Fire live). Colours mix where the smoke meets")
    bpy.types.Object.sloppy_fire_dye_color = bpy.props.FloatVectorProperty(
        name="Smoke Colour", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.9, 0.2, 0.6),
        description="The colour of this emitter's smoke")
    if _geom_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_geom_update)
    for lst in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_links not in lst:
            lst.append(_undo_links)
    if _load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_post)
    for lst, fn in _TL_HANDLERS():
        if fn not in lst:
            lst.append(fn)
    bpy.app.timers.register(lambda: _load_post(None) and None, first_interval=0.5)   # enabled in an open file
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:                                       # Esc pauses a playing fire (only while one plays: see the poll)
        for km_name, space in (("3D View", "VIEW_3D"), ("Screen", "EMPTY")):
            km = kc.keymaps.new(name=km_name, space_type=space)
            _KEYMAPS.append((km, km.keymap_items.new(SLOPPYFIRE_OT_live_pause_all.bl_idname, "ESC", "PRESS")))
    if not bpy.app.timers.is_registered(_preview_tick):
        bpy.app.timers.register(_preview_tick, first_interval=0.5, persistent=True)


def _TL_HANDLERS():
    h = bpy.app.handlers
    return ((h.animation_playback_pre, _playback_pre), (h.animation_playback_post, _playback_post), (h.frame_change_post, _frame_change))


def unregister():
    global _DRAW_HANDLE
    if _geom_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_geom_update)
    for lst in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_links in lst:
            lst.remove(_undo_links)
    if bpy.app.timers.is_registered(_links_check):
        bpy.app.timers.unregister(_links_check)
    if _load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_load_post)
    for lst, fn in _TL_HANDLERS():
        if fn in lst:
            lst.remove(fn)
    del bpy.types.Object.sloppy_fire_dye, bpy.types.Object.sloppy_fire_dye_color, bpy.types.Object.sloppy_fire_force
    del bpy.types.Object.sloppy_fire_emitter
    del bpy.types.Scene.sloppy_fire_psystems
    del bpy.types.Object.sloppy_fire_psystems
    if _PREVIEWS.get("pc") is not None:
        bpy.utils.previews.remove(_PREVIEWS.pop("pc"))
    if _PREVIEWS.get("ramps") is not None:
        bpy.utils.previews.remove(_PREVIEWS.pop("ramps"))
    _PRESET_ITEMS.clear()
    bpy.utils.unregister_class(SloppyFireParticles)
    _FIELDS.clear()
    _DUMMY.clear()
    _PLAYING.clear()
    if bpy.app.timers.is_registered(_preview_tick):
        bpy.app.timers.unregister(_preview_tick)
    if bpy.app.timers.is_registered(_box_check):
        bpy.app.timers.unregister(_box_check)
    for name in list(_PREVIEW):
        remove_preview(name)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _DRAW_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        _DRAW_HANDLE = None
    global _STATUS_HANDLE
    if _STATUS_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_STATUS_HANDLE, "WINDOW")
        _STATUS_HANDLE = None
    for km, kmi in _KEYMAPS:
        km.keymap_items.remove(kmi)
    _KEYMAPS.clear()
    _STEP_MS.clear()
    for sim in SIMS.values():
        sim.free()
    SIMS.clear()
    _SHADER_CACHE.clear()
    _VARIANTS.clear()
    global _BOX, _PART
    _BOX = _PART = None
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
