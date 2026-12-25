"""Render a thumbnail of every live preset into thumbs/<PRESET>.png (run inside Blender with the add-on enabled).
Dev tool: python3 agent_exec.py --file promo/make_thumbs.py in the agent's nested Blender session.
TF_THUMBS_ONLY=KEY1,KEY2 renders only those (the environment of BLENDER, not of agent_exec: else set
bpy.app.driver_namespace["tf_thumbs_only"] = "KEY1,KEY2" first); TF_THUMBS_OUT=dir writes there instead of thumbs/.

The look follows the maintainer's test scene: a log-shaped emitter, a 3/4 view slightly from above, a dark background with a faint
floor grid, Filmic High Contrast, resolution 128 and 4 substeps."""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sprites = sys.modules["bl_ext.user_default.sloppy_fire.sprites"]
OUT = os.environ.get("TF_THUMBS_OUT") or os.path.join(os.path.dirname(live.__file__), "thumbs")
SIZE, SS = 160, 2                  # rendered at SIZE * SS, then averaged down: clean edges
# the viewport draws the fire's values straight to the screen (no view transform, no sRGB curve): RAW saves them the same way,
# so a thumbnail looks like the fire in the viewport. TF_THUMBS_RAW=0: through the scene's view transform like a render instead
RAW = os.environ.get("TF_THUMBS_RAW", "1") != "0"
ONLY = os.environ.get("TF_THUMBS_ONLY", "") or bpy.app.driver_namespace.get("tf_thumbs_only", "")
AZIM, ELEV, FOV = 248.6, 12.0, 32.0   # the camera of the test scene: in front of the log, a little to the side and above
SMALL = ("TORCH", "GRINDER_SPARKS", "ROAD_FLARE")                                  # one flame, not a row along a log
WICK = ("LANTERN", "INCENSE", "SPARKLER", "FAIRY_DUST", "MATCH", "CIGARETTE")                         # a thin cylinder: one small flame or thread
STEPS = dict(MUSHROOM=78, SPIRIT=130, GRENADE=12, DAM_BREAK=15, SMOKE_BOMB=110, SANDSTORM=75, WATERFALL=110, DARK_ENERGY=140, OIL_FIRE=125, RED_FLARE=50)   # the best moment
DOWN = ("ROCKET", "THRUSTER")                                     # jets that point down: the log up in the air
LIGHT = ("BLACK_SMOKE", "FUEL_TANK", "INK_DROP", "INK_STREAM", "MUD")   # dark smoke and inks: on mid grey, or they vanish


def scene_setup(cat, shape):
    """The emitter for this category: a log (fire, smoke, jets, magic), a short block (explosions), or Sloppy Fire's own (clouds, liquids)"""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    s = bpy.context.scene.sloppy_fire
    if shape == "OWN":                        # the preset makes its own emitter (a ring, a disc)
        bpy.context.scene.cursor.location = (0, 0, 0)
        em = live._new_emitter(bpy.context, s)
        em[live.AUTO_EMITTER] = live._emitter_shape(s)       # not a mesh of the user's: the preset's own box size
    elif cat in ("CLOUD", "LIQUID"):
        s["live_preset_category"] = [c[0] for c in live.CATEGORIES].index(cat)   # no preset change yet
        bpy.context.scene.cursor.location = (0, 0, 0)
        em = live._new_emitter(bpy.context, s)
    else:
        size = {"EXPLOSION": (0.3, 1.16, 0.11), "SMALL": (0.2, 0.2, 0.2)}.get(shape, (0.3, 2.0, 0.12))
        z = 3.0 if shape == "DOWN" else size[2] / 2
        if shape == "WICK":
            bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.12, location=(0, 0, 0.06))
        else:
            bpy.ops.mesh.primitive_cube_add(location=(0, 0, z), scale=(size[0] / 2, size[1] / 2, size[2] / 2))
        em = bpy.context.active_object
    bpy.ops.object.select_all(action="DESELECT")
    em.select_set(True)
    bpy.context.view_layer.objects.active = em
    bpy.ops.sloppy_fire.live_start()
    live._PLAYING.clear()
    return next(o for o in bpy.data.objects if o.get(live.LIVE_TAG))


def content_box(sim, dom, s):
    a = sim.read_scalars()
    vis = (a[..., 0] * s.live_smoke_density > 0.03) | (a[..., 3] > 0.03)
    if not vis.any():
        return None
    zs, ys, xs = (np.flatnonzero(vis.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
    n = sim.N
    box = live._box(dom, sim)
    return (box @ Vector((xs[0] / n[0], ys[0] / n[1], zs[0] / n[2])),
            box @ Vector(((xs[-1] + 1) / n[0], (ys[-1] + 1) / n[1], (zs[-1] + 1) / n[2])))


def view_34(lo, hi):
    c = (lo + hi) * 0.5
    r = (hi - lo).length * 0.5
    a, e = math.radians(AZIM), math.radians(ELEV)
    d = Vector((-math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    dist = r / math.sin(math.radians(FOV) / 2) * 0.92
    eye = c + d * dist
    fwd = (c - eye).normalized()
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(fwd)
    cam = Matrix((right, up, -fwd)).transposed().to_4x4()
    cam.translation = eye
    f, near, far = 1.0 / math.tan(math.radians(FOV) / 2), 0.05, dist * 4
    proj = Matrix(((f, 0, 0, 0), (0, f, 0, 0), (0, 0, (far + near) / (near - far), 2 * far * near / (near - far)), (0, 0, -1, 0)))
    return proj @ cam.inverted(), eye


CURVE = (124 / 255, 201 / 255)        # a brightening tone curve through black, this point and white (the maintainer's pick)


def tone_curve(v, mid=CURVE):
    """Natural cubic spline through (0, 0), mid, (1, 1), like a Curves tool in an image editor. v: values 0..1"""
    (a, b), v = mid, np.clip(v, 0.0, 1.0)
    m = 6.0 * ((1.0 - b) / (1.0 - a) - b / a) / (2.0 * 1.0)      # the second derivative at the middle point (zero at both ends)
    lo = b * v / a - m * a * a / 6.0 * (v / a - (v / a) ** 3)
    t = (1.0 - v) / (1.0 - a)
    hi = b * t + (1.0 - t) - m * (1.0 - a) ** 2 / 6.0 * (t - t ** 3)
    return np.clip(np.where(v < a, lo, hi), 0.0, 1.0)


def ball(w, h, persp, centre, radius):
    """Ray-trace a ball (the emitter): window depth 0..1 (1 = miss) and a dark shade, like the black emitter in the viewport"""
    M = np.array(persp, np.float64)
    Mi = np.linalg.inv(M)
    xs = (np.arange(w) + 0.5) / w * 2 - 1
    ys = (np.arange(h) + 0.5) / h * 2 - 1
    X, Y = np.meshgrid(xs, ys)
    def unproject(z):
        P = np.stack([X, Y, np.full_like(X, z), np.ones_like(X)], -1) @ Mi.T
        return P[..., :3] / P[..., 3:4]
    o, f = unproject(-1.0), unproject(1.0)
    d = f - o
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    oc = o - np.array(centre)
    b = (oc * d).sum(-1)
    c = (oc * oc).sum(-1) - radius * radius
    disc = b * b - c
    hit = disc > 0
    t = -b - np.sqrt(np.where(hit, disc, 0.0))
    P = o + d * t[..., None]
    clip = np.concatenate([P, np.ones(P.shape[:2] + (1,))], -1) @ M.T
    depth = np.where(hit, clip[..., 2] / clip[..., 3] * 0.5 + 0.5, 1.0)
    n = (P - np.array(centre)) / radius
    ndl = np.clip((n * np.array((0.45, -0.55, 0.7)) / np.linalg.norm((0.45, -0.55, 0.7))).sum(-1), 0, 1)
    shade = (0.012 + 0.03 * ndl)[..., None] * np.ones(3)
    return depth.astype(np.float32), hit, shade.astype(np.float32)


def background(w, h, persp, floor_z, light=False):
    """A dark (light: mid grey) gradient with a vignette and a faint floor grid (0.25 m) seen through the same camera"""
    yy = np.linspace(0, 1, h)[:, None]
    top, bot = ((np.array((0.3, 0.3, 0.31)), np.array((0.44, 0.44, 0.45))) if light else
                (np.array((0.07, 0.07, 0.076)), np.array((0.15, 0.15, 0.16)))) if RAW else (np.array((0.006, 0.006, 0.008)), np.array((0.03, 0.03, 0.034)))
    bg = np.broadcast_to((bot + (top - bot) * yy[..., None]), (h, w, 3)).astype(np.float32).copy()
    xx = np.linspace(-1, 1, w)[None, :]
    bg *= (1.0 - 0.35 * (xx ** 2 + (yy * 2 - 1) ** 2) / 2)[..., None]
    R, step = 6.0, 0.25
    M = np.array(persp, np.float64)
    g = np.zeros((h, w), np.float32)
    u = np.linspace(-R, R, 4 * max(w, h))
    segs = []
    for t in np.arange(-R, R + 1e-6, step):
        segs.append(np.stack([np.full_like(u, t), u], 1))
        segs.append(np.stack([u, np.full_like(u, t)], 1))
    xy = np.concatenate(segs)
    P = np.concatenate([xy, np.full((len(xy), 1), floor_z), np.ones((len(xy), 1))], 1) @ M.T
    P = P[P[:, 3] > 0.01]
    sx = (P[:, 0] / P[:, 3] * 0.5 + 0.5) * w - 0.5
    sy = (P[:, 1] / P[:, 3] * 0.5 + 0.5) * h - 0.5
    inside = (sx >= 0) & (sx < w - 1) & (sy >= 0) & (sy < h - 1)
    sx, sy, dep = sx[inside], sy[inside], P[inside, 3]
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = sx - x0, sy - y0
    wt = np.clip(4.0 / dep, 0.0, 1.0)                              # far lines fade
    for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(g, (y0 + dy, x0 + dx), k * wt)
    g = np.clip(g * (w / 640.0), 0, 1)
    return bg + g[..., None] * (np.array((0.1, 0.1, 0.11), np.float32) if RAW else np.array((0.06, 0.06, 0.068), np.float32))


def set_view(sc):
    vs = sc.view_settings
    keep = (vs.view_transform, vs.look, vs.exposure)
    vs.view_transform = "Filmic"
    vs.look = next((i.identifier for i in vs.bl_rna.properties["look"].enum_items if "High Contrast" in i.identifier), "None")
    vs.exposure = 0.0
    return keep


def main():
    os.makedirs(OUT, exist_ok=True)
    sc = bpy.context.scene
    s = sc.sloppy_fire
    sc.sloppy_fire_psystems.clear()
    s.live_follow = s.live_fit_path = False
    keep = set_view(sc)
    dom, shape = None, None
    try:
        for key, (cat, _name, _desc, _over) in live.PRESETS.items():
            if (ONLY and key not in ONLY.split(",")) or key not in sys.modules[live.__package__ + ".live_presets"]._BUILTIN:   # never the user's own presets
                continue
            want = cat if cat in ("CLOUD", "LIQUID", "EXPLOSION") and key != "DAM_BREAK" else "LOG"
            want = "SMALL" if key in SMALL else "WICK" if key in WICK else "DOWN" if key in DOWN else want
            s = sc.sloppy_fire                        # what a new fire starts with
            if _over.get("emitter") or key == "RED_FLARE" or (cat == "MAGIC" and key not in WICK):   # magic: the ball Sloppy Fire makes for it
                s.live_preset_category = cat
                live.apply_preset(s, key)             # _new_emitter reads the preset's shape
                want, shape = "OWN", None
            if want != shape:
                dom, shape = scene_setup(cat, want), want
            s = live.fire_settings(dom)               # the fire has its own settings
            s.live_follow = s.live_fit_path = False
            s.live_preset_category = cat
            live.apply_preset(s, key)                 # applies the preset and restarts
            s.live_resolution = 128
            s.live_substeps = 4
            if dom.get(live.LIVE_TAG + "_manual_box"):
                del dom[live.LIVE_TAG + "_manual_box"]
            sim = live.new_sim(dom, s, refit=True)
            if os.environ.get("TF_THUMBS_OVER"):
                for k, v in eval(os.environ["TF_THUMBS_OVER"]).items():
                    setattr(s, k, v)
            burst = s.live_emit_duration > 0.0
            last = (s.live_bursts - 1) * max(s.live_burst_gap, s.live_emit_duration) * 0.5   # several bursts: into the middle of them
            steps = int(min(60, (s.live_emit_duration + last) * 24 + 26)) if burst else (130 if cat in ("SMOKE", "CLOUD", "LIQUID") else 100)
            if cat == "CLOUD":
                steps = 300                                   # 12.5 s: before that every cloud is the same young puff
            if cat == "LIQUID":
                steps = 110 if burst else 130                 # a drop or a dam break needs time to sink or surge
            steps = STEPS.get(key, steps)
            if os.environ.get("TF_THUMBS_STEPS"):
                steps = int(os.environ["TF_THUMBS_STEPS"])
            for _ in range(steps):
                for _k in range(s.live_substeps):
                    sim.step(s, 1.0 / 24.0 * s.live_speed / s.live_substeps)
            lo, hi = content_box(sim, dom, s) or (dom.matrix_world @ Vector(dom.bound_box[0]), dom.matrix_world @ Vector(dom.bound_box[6]))
            if s.live_particles != "NONE":            # the particles fly beyond the gas: frame at least 0.6 m
                c, h = (lo + hi) * 0.5, Vector(max(0.3, (hi[i] - lo[i]) * 0.5) for i in range(3))
                lo, hi = c - h, c + h
            persp, eye = view_34(lo, hi)
            W = SIZE * SS
            hit = None
            if cat == "MAGIC" and shape == "OWN" and not _over.get("emitter"):   # show the black ball the fire comes from
                em = bpy.data.objects.get(dom.get("emitters", [""])[0])
                bb = [em.matrix_world @ Vector(v) for v in em.bound_box]
                lo_e, hi_e = Vector([min(v[i] for v in bb) for i in range(3)]), Vector([max(v[i] for v in bb) for i in range(3)])
                zd, hit, shade = ball(W, W, persp, tuple((lo_e + hi_e) / 2), max(hi_e - lo_e) / 2)
            px = sprites._render(dom.name, sim, dom, s, persp, eye, W, W, scene_depth=zd if hit is not None else None)
            floor = min(c[2] for c in (dom.matrix_world @ Vector(v) for v in dom.bound_box)) if shape == "DOWN" else 0.0
            base = background(W, W, persp, floor, key in LIGHT)
            if hit is not None:
                base = np.where(hit[..., None], shade, base)
            px[..., :3] += base * (1.0 - px[..., 3:4])   # the colours are premultiplied
            px[..., 3] = 1.0
            px = px.reshape(SIZE, SS, SIZE, SS, 4).mean(axis=(1, 3))
            if RAW:
                px[..., :3] = tone_curve(px[..., :3])
            sprites._save(os.path.join(OUT, f"{key}{os.environ.get('TF_THUMBS_SUFFIX', '')}.png"), px, "PNG", not RAW, sc)
            print("THUMB", key, steps, sim.N)
    finally:
        sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = keep


main()
