#  Sloppy Fire - sprite sheet / flipbook export of the live GPU fire, for game engines
#  (c) 2026 Slop Forge contributors (made with AI)
#
# ##### BEGIN GPL LICENSE BLOCK #####
#  This program is free software; you can redistribute it and/or modify it under the terms of the GNU General Public
#  License as published by the Free Software Foundation; either version 3 of the License, or (at your option) any later
#  version. This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY.
# ##### END GPL LICENSE BLOCK #####
"""Run the live fire again from the start and draw every exported frame offscreen with the viewport shader.
Passes: full image, smoke, flames, alpha, motion vectors and six-way lightmaps (Unity VFX Graph layout)"""

import json
import os

import bpy
import gpu
import numpy as np
from mathutils import Matrix, Vector

from . import live

PASSES = (("sprite_full", "Full Image", "The fire as the viewport shows it"),
          ("sprite_smoke", "Smoke", "Only the lit smoke, no flames"),
          ("sprite_flames", "Flames", "Only the glowing fire"),
          ("sprite_alpha", "Alpha", "How opaque the volume is (greyscale)"),
          ("sprite_masks", "Masks", "Data: R = smoke coverage, G = flames, B = heat of what is seen"),
          ("sprite_depth", "Depth", "Data: distance to the smoke's surface, 0 = nearest, 1 = farthest over all frames; alpha = covered"),
          ("sprite_normal", "Normal From Density", "Data: the smoke surface's normal in view space, RGB = 0.5 + normal / 2 (+X right, +Y up, +Z to the viewer)"),
          ("sprite_motion", "Motion Vectors", "Screen motion per frame for frame blending: RG, 0.5 = no motion"),
          ("sprite_sixway", "Six-Way Lightmaps", "Two sheets for lit smoke in game engines (Unity VFX Graph): "
                                                 "RGB = light from right, top, back + alpha, and left, bottom, front + flames"))

SPRITE_PROPS = dict(
    sprite_layout=bpy.props.EnumProperty(name="Layout", default="SHEET",
                                         items=[("SHEET", "Sheet", "All frames in one image, in rows and columns"),
                                                ("SEQUENCE", "Sequence", "One image per frame")]),
    sprite_columns=bpy.props.IntProperty(name="Columns", default=8, min=1, max=32),
    sprite_rows=bpy.props.IntProperty(name="Rows", default=8, min=1, max=32),
    sprite_cell=bpy.props.IntProperty(name="Cell Size", default=256, min=16, max=2048, description="Pixels of one frame (the longer side)"),
    sprite_count=bpy.props.IntProperty(name="Frames", default=64, min=1, max=1024, description="Frames to export (Sequence layout)"),
    sprite_first=bpy.props.IntProperty(name="First Frame", default=10, min=0, description="Simulated frames before the first exported one"),
    sprite_step=bpy.props.IntProperty(name="Frame Step", default=1, min=1, max=16, description="Simulated frames between two exported frames"),
    sprite_view=bpy.props.EnumProperty(name="View", default="AUTO",
                                       items=[("AUTO", "Auto Fit", "Front view of the fire, framed tightly around all exported frames"),
                                              ("CAMERA", "Camera", "The scene camera")]),
    sprite_loop=bpy.props.IntProperty(name="Seamless Loop", default=0, min=0, max=64,
                                      description="Crossfade the end into the start over this many frames, so the sheet loops. 0 = off. "
                                                  "Start the loop after the fire filled the frame (First Frame 40 or later)"),
    sprite_source=bpy.props.EnumProperty(name="Source", default="SIMULATE",
                                         items=[("SIMULATE", "Simulate", "Run the live fire again from the start"),
                                                ("BAKED", "Baked", "Read the baked frames (First Frame counts from the bake's first frame)")]),
    sprite_bloom=bpy.props.FloatProperty(name="Bloom", default=0.0, min=0.0, max=2.0, description="Soft glow around bright fire (colour passes)"),
    sprite_vignette=bpy.props.FloatProperty(name="Vignette", default=0.0, min=0.0, max=1.0,
                                            description="Fade towards the cell's edges, so nothing ends in a hard line (colour passes and alpha)"),
    sprite_posterize=bpy.props.IntProperty(name="Posterize", default=0, min=0, max=32,
                                           description="Only this many levels per colour channel: a stylised, flat look. 0 = off"),
    sprite_folder=bpy.props.StringProperty(name="Folder", default="//sprites/", subtype="DIR_PATH"),
    sprite_format=bpy.props.EnumProperty(name="Format", default="PNG",
                                         items=[("PNG", "PNG", "8 bit, with the scene's view transform (colour passes)"),
                                                ("TARGA", "TGA", "8 bit, with the scene's view transform (colour passes)"),
                                                ("OPEN_EXR", "EXR", "Linear float")]),
    sprite_straight=bpy.props.BoolProperty(name="Straight Alpha", default=False,
                                           description="EXR: colours not multiplied by alpha (off: premultiplied). PNG and TGA files always have straight alpha"),
    **{k: bpy.props.BoolProperty(name=n, description=d, default=(k == "sprite_full")) for k, n, d in PASSES},
)


def _ortho(half_w, half_h, depth=1000.0):
    return Matrix(((1.0 / half_w, 0, 0, 0), (0, 1.0 / half_h, 0, 0), (0, 0, -1.0 / depth, 0), (0, 0, 0, 1)))


def _front_view(dom, sim, bounds, aspect):
    """Orthographic front view (looking along the domain's +Y) fitting bounds = (x0, z0, x1, z1) in box space [0,1].
    -> (persp, cam_world, right, up, forward)"""
    box = live._box(dom, sim)
    x0, z0, x1, z1 = bounds
    a, b = box @ Vector((x0, 0.5, z0)), box @ Vector((x1, 0.5, z1))
    rot = dom.matrix_world.to_3x3().normalized()
    right, up, fwd = rot @ Vector((1, 0, 0)), rot @ Vector((0, 0, 1)), rot @ Vector((0, 1, 0))
    c = (a + b) * 0.5
    hw, hh = abs((b - a).dot(right)) * 0.5 * 1.06, abs((b - a).dot(up)) * 0.5 * 1.06
    if hw / max(hh, 1e-6) < aspect:                      # keep the cell's shape: grow the narrow side
        hw = hh * aspect
    else:
        hh = hw / aspect
    cam_m = Matrix((right, up, -fwd)).transposed().to_4x4()   # camera looks along its -Z = +Y of the domain
    cam_m.translation = c
    persp = _ortho(hw, hh) @ cam_m.inverted()
    return persp, c - fwd * 1e4, right, up, fwd


def _content_bounds(sim, s):
    """(x0, z0, x1, z1) in box space of what is visible (smoke or fire) now, or None"""
    a = sim.read_scalars()
    vis = (a[..., 0] * s.live_smoke_density > 0.02) | (a[..., 3] > 0.02)
    if not vis.any():
        return None
    zs = np.flatnonzero(vis.any(axis=(1, 2)))
    xs = np.flatnonzero(vis.any(axis=(0, 1)))
    n = sim.N
    return xs[0] / n[0], zs[0] / n[2], (xs[-1] + 1) / n[0], (zs[-1] + 1) / n[2]


def _render(name, sim, dom, s, persp, cam_world, w, h, mode=0.0, fdt=0.0, particles=True, scene_depth=None):
    """scene_depth (h, w) window depth 0..1 of solid things (1 = nothing): the fire stops there"""
    ofs = gpu.types.GPUOffScreen(w, h, format="RGBA32F")
    if scene_depth is None:
        depth = gpu.types.GPUTexture((w, h), format="R32F")
        depth.clear(format="FLOAT", value=(1.0,))
    else:
        depth = gpu.types.GPUTexture((w, h), format="R32F",
                                     data=gpu.types.Buffer("FLOAT", w * h, np.ascontiguousarray(scene_depth, np.float32).ravel().tolist()))
    with ofs.bind():
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=(0.0, 0.0, 0.0, 0.0))
        live._draw_sim(name, sim, dom, s, persp, cam_world, (0, 0, w, h), depth, mode, fdt, particles)
        px = np.array(fb.read_color(0, 0, w, h, 4, 0, "FLOAT").to_list(), np.float32).reshape(h, w, 4)
    ofs.free()
    return px


def _blur(img, r):
    """Cheap wide blur: box blur (summed area) along both axes, twice"""
    if r < 1:
        return img
    out = img
    for _ in range(2):
        for ax in (0, 1):
            pad = [(0, 0)] * out.ndim
            pad[ax] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=ax)
            n = out.shape[ax]
            hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax)
            lo = np.take(c, np.arange(0, n), axis=ax)
            out = (hi - lo) / (2 * r + 1)
    return out


def _finish(px, s, colour):
    """Bloom, vignette, posterize on one frame (h, w, 4) premultiplied"""
    h, w = px.shape[:2]
    if colour and s.sprite_bloom > 0.0:
        bright = np.clip(px[..., :3] - 0.6, 0.0, None)
        px = px.copy()
        px[..., :3] += _blur(bright, max(1, w // 24)) * s.sprite_bloom * 2.0
    if s.sprite_vignette > 0.0:
        y, x = np.mgrid[0:h, 0:w]
        d = np.maximum(np.abs((x + 0.5) / w - 0.5), np.abs((y + 0.5) / h - 0.5)) * 2.0      # 0 centre, 1 edge
        v = np.clip((1.0 - d) / max(s.sprite_vignette * 0.5, 1e-3), 0.0, 1.0)[..., None]
        v = v * v * (3.0 - 2.0 * v)
        if colour:
            px = px * v                                        # premultiplied: colour and alpha together
        else:                                                  # data passes: fade the channel that holds coverage
            px = px.copy()
            if px[..., 3].min() >= 1.0:                        # alpha pass (greyscale rgb, alpha 1)
                px[..., :3] *= v
            else:                                              # six-way: alpha in a
                px[..., 3:4] *= v
    if colour and s.sprite_posterize > 1:
        n = s.sprite_posterize - 1
        a = np.maximum(px[..., 3:4], 1e-4)
        st = np.round(np.clip(px[..., :3] / a, 0.0, 1.0) * n) / n
        px = np.concatenate([st * px[..., 3:4], np.round(px[..., 3:4] * n) / n], axis=-1)
    return px


def _flipbook_plane(context, path, cols, rows, count, w, h, fps_div, name, straight=False):
    """A plane that plays the sheet: its material picks the cell of the current frame (a driver on #frame)"""
    img = bpy.data.images.load(path, check_existing=True)
    img.alpha_mode = "STRAIGHT" if straight else "PREMUL"
    img.reload()
    mesh = bpy.data.meshes.get(name) or bpy.data.meshes.new(name)
    mesh.clear_geometry()
    hw, hh = (1.0, h / w) if w >= h else (w / h, 1.0)
    mesh.from_pydata([(-hw, 0, 0), (hw, 0, 0), (hw, 0, 2 * hh), (-hw, 0, 2 * hh)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap") if not mesh.uv_layers else mesh.uv_layers[0]
    for li, co in zip(range(4), ((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[li].uv = co
    ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, mesh)
    if ob.name not in context.scene.collection.all_objects:
        context.scene.collection.objects.link(ob)
    ob.location = context.scene.cursor.location
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    nt = mat.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    out = N("ShaderNodeOutputMaterial")
    frame = N("ShaderNodeValue")
    frame.label = "Sprite Frame"
    fc = frame.outputs[0].driver_add("default_value")
    fc.driver.expression = f"floor(max(frame - {context.scene.frame_start}, 0) / {fps_div}) % {count}"
    col = N("ShaderNodeMath"); col.operation = "MODULO"; col.inputs[1].default_value = cols
    row = N("ShaderNodeMath"); row.operation = "DIVIDE"; row.inputs[1].default_value = cols
    rowf = N("ShaderNodeMath"); rowf.operation = "FLOOR"
    flip = N("ShaderNodeMath"); flip.operation = "SUBTRACT"; flip.inputs[0].default_value = rows - 1
    comb = N("ShaderNodeCombineXYZ")
    tc = N("ShaderNodeTexCoord")
    add = N("ShaderNodeVectorMath"); add.operation = "ADD"
    div = N("ShaderNodeVectorMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = (cols, rows, 1.0)
    tex = N("ShaderNodeTexImage"); tex.image = img; tex.interpolation = "Linear"
    emis = N("ShaderNodeEmission")
    transp = N("ShaderNodeBsdfTransparent")
    addsh = N("ShaderNodeAddShader")
    mixs = N("ShaderNodeMixShader")
    L = nt.links.new
    L(frame.outputs[0], col.inputs[0]); L(frame.outputs[0], row.inputs[0]); L(row.outputs[0], rowf.inputs[0])
    L(rowf.outputs[0], flip.inputs[1]); L(col.outputs[0], comb.inputs[0]); L(flip.outputs[0], comb.inputs[1])
    L(tc.outputs["UV"], add.inputs[0]); L(comb.outputs[0], add.inputs[1]); L(add.outputs[0], div.inputs[0])
    L(div.outputs[0], tex.inputs[0])
    # premultiplied sheet: colour adds light, alpha hides what is behind
    pre = N("ShaderNodeVectorMath"); pre.operation = "SCALE"        # the texture node gives straight colour: x alpha = light added
    L(tex.outputs["Color"], pre.inputs[0]); L(tex.outputs["Alpha"], pre.inputs["Scale"])
    L(pre.outputs[0], emis.inputs["Color"])
    L(tex.outputs["Alpha"], mixs.inputs[0]); L(transp.outputs[0], mixs.inputs[1])
    black = N("ShaderNodeBsdfDiffuse"); black.inputs["Color"].default_value = (0, 0, 0, 1)
    L(black.outputs[0], mixs.inputs[2])
    L(mixs.outputs[0], addsh.inputs[0]); L(emis.outputs[0], addsh.inputs[1]); L(addsh.outputs[0], out.inputs["Surface"])
    for i, n in enumerate(nt.nodes):
        n.location = (i % 6 * 200, -(i // 6) * 250)
    mesh.materials.clear()
    mesh.materials.append(mat)
    return ob


def _lum(px):
    return px[..., 0] * 0.2126 + px[..., 1] * 0.7152 + px[..., 2] * 0.0722


def _save(path, px, fmt, colour, scene):
    """px (h, w, 4) linear, bottom row first. colour: apply the scene's view transform (PNG colour passes)"""
    h, w = px.shape[:2]
    data_png = fmt in ("PNG", "TARGA") and not colour        # data: bytes as they are (a float image would be un-premultiplied on save)
    img = bpy.data.images.new("TF Sprite Tmp", w, h, alpha=True, float_buffer=not data_png)
    try:
        if not (fmt in ("PNG", "TARGA") and colour):
            img.colorspace_settings.name = "Non-Color"     # before the pixels: changing it resets a generated image
        img.pixels.foreach_set(np.ascontiguousarray(np.clip(px, 0.0, 1.0) if data_png else px, np.float32).ravel())
        if fmt in ("PNG", "TARGA") and colour:
            st = scene.render.image_settings
            old = (st.file_format, st.color_mode, st.color_depth)
            try:
                st.file_format, st.color_mode = fmt, "RGBA"
                if fmt == "PNG":
                    st.color_depth = "8"
                img.save_render(path, scene=scene)       # Blender stores straight alpha in 8-bit files
            finally:
                st.file_format, st.color_mode, st.color_depth = old
        else:
            img.file_format = fmt
            img.save(filepath=path)
    finally:
        bpy.data.images.remove(img)


class SLOPPYFIRE_OT_sprite_export(bpy.types.Operator):
    bl_idname = "sloppy_fire.sprite_export"
    bl_label = "Export Sprites"
    bl_description = ("Run the live fire again from the start and save its frames as a sprite sheet (or an image sequence) "
                      "for game engines, with the chosen passes")
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return live.find_live_domain(context) is not None

    def execute(self, context):
        scene = context.scene
        s = scene.sloppy_fire                                    # the sprite options (the scene's)
        dom = live.find_live_domain(context)
        fs = live.fire_settings(dom)                             # the fire's own settings
        live._PLAYING.discard(dom.name)
        vol = None
        if s.sprite_source == "BAKED":
            vol = next((o for o in live._baked_volumes(scene) if o.get(live.LIVE_TAG + "_baked") == dom.name), None)
            if vol is None:
                self.report({"ERROR"}, "Bake this fire first, or set Source to Simulate")
                return {"CANCELLED"}
        passes = [k for k, _n, _d in PASSES if getattr(s, k)]
        if not passes:
            self.report({"ERROR"}, "Pick at least one pass")
            return {"CANCELLED"}
        straight = s.sprite_straight or s.sprite_format != "OPEN_EXR"
        folder = s.sprite_folder
        if folder.startswith("//") and not bpy.data.filepath:      # unsaved file: "//" means nothing yet
            folder = os.path.join(bpy.app.tempdir, folder[2:] or "sprites")
        folder = bpy.path.abspath(folder) or os.path.join(bpy.app.tempdir, "sprites")
        try:
            os.makedirs(folder, exist_ok=True)                   # before the slow part
        except OSError as e:
            self.report({"ERROR"}, f"Can't write to {folder}: {e}")
            return {"CANCELLED"}
        dom_matrix = dom.matrix_world.copy()                     # Follow Emitters moves the box: put it back after
        sheet = s.sprite_layout == "SHEET"
        count = s.sprite_columns * s.sprite_rows if sheet else s.sprite_count
        loop = min(s.sprite_loop, count)
        total = count + loop                                    # the loop blends frames past the end into the start
        aspect = 1.0
        if s.sprite_view == "CAMERA":
            if scene.camera is None:
                self.report({"ERROR"}, "The scene has no camera")
                return {"CANCELLED"}
            aspect = scene.render.resolution_x / scene.render.resolution_y
        w = s.sprite_cell if aspect >= 1.0 else max(8, int(round(s.sprite_cell * aspect)))
        h = s.sprite_cell if aspect < 1.0 else max(8, int(round(s.sprite_cell / aspect)))
        fdt = 1.0 / 24.0 * fs.live_speed                          # simulated seconds per frame
        wm = context.window_manager

        def frames():
            """Run the fire from the start (or read the bake); yield (index, sim, box object) at every exported frame"""
            if vol is not None:
                bv = live._BakedView(vol)
                for k in range(total):
                    bv.load(vol, vol.data.frame_start + s.sprite_first + k * s.sprite_step, fs)
                    yield k, bv, vol
                return
            if fs.live_follow:
                live._own_frame_set(scene, scene.frame_start)   # (not a "back to the start" that restarts the fires)
            sim = live.new_sim(dom, fs, refit=fs.live_follow)
            k = 0
            for i in range(s.sprite_first + (total - 1) * s.sprite_step + 1):
                live._own_frame_set(scene, scene.frame_start + i)
                for _ in range(fs.live_substeps):
                    sim.step(fs, fdt / fs.live_substeps)
                if i >= s.sprite_first and (i - s.sprite_first) % s.sprite_step == 0:
                    yield k, sim, dom
                    k += 1

        frame_before = scene.frame_current
        wm.progress_begin(0, total * 2)
        try:
            # 1. framing
            if s.sprite_view == "AUTO":
                bounds = None
                for k, sim, _box_ob in frames():
                    wm.progress_update(k)
                    b = _content_bounds(sim, fs)
                    if b is not None:
                        bounds = b if bounds is None else (min(bounds[0], b[0]), min(bounds[1], b[1]), max(bounds[2], b[2]), max(bounds[3], b[3]))
                if bounds is None:
                    self.report({"ERROR"}, "Nothing to see in these frames")
                    return {"CANCELLED"}
            # 2. draw every frame and pass
            out = {p: [] for p in passes}
            if "sprite_sixway" in passes:
                out["sixway_b"] = []
            mrange = 0.0
            drange = [1e30, -1e30]
            for k, sim, ob in frames():
                wm.progress_update(total + k)
                if s.sprite_view == "AUTO":
                    persp, eye, right, up, fwd = _front_view(ob, sim, bounds, w / h)
                else:
                    cam = scene.camera
                    depsgraph = context.evaluated_depsgraph_get()
                    persp = cam.calc_matrix_camera(depsgraph, x=w, y=h) @ cam.matrix_world.inverted()
                    rot = cam.matrix_world.to_3x3().normalized()
                    right, up, fwd = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0)), rot @ Vector((0, 0, -1))
                    eye = cam.matrix_world.translation
                    if cam.data.type == "ORTHO":                 # parallel rays: the eye far behind the view
                        eye = eye - fwd * 1e4
                name = ob.name
                full = _render(name, sim, ob, s, persp, eye, w, h) if {"sprite_full", "sprite_alpha"} & set(passes) else None
                if "sprite_full" in passes:
                    out["sprite_full"].append(full)
                if "sprite_alpha" in passes:
                    a = full[..., 3:4]
                    out["sprite_alpha"].append(np.concatenate([a, a, a, np.ones_like(a)], axis=-1))
                if "sprite_smoke" in passes:
                    out["sprite_smoke"].append(_render(name, sim, ob, s, persp, eye, w, h, mode=3.0, particles=False))
                flames = None
                if "sprite_flames" in passes or "sprite_sixway" in passes:
                    flames = _render(name, sim, ob, s, persp, eye, w, h, mode=2.0)
                    if "sprite_flames" in passes:
                        out["sprite_flames"].append(flames)
                if "sprite_motion" in passes:
                    m = _render(name, sim, ob, s, persp, eye, w, h, mode=1.0, fdt=fdt * s.sprite_step, particles=False)
                    seen = m[..., 3] > 0.05
                    if seen.any():
                        mrange = max(mrange, float(np.abs(m[..., :2][seen]).max()))
                    out["sprite_motion"].append(m)
                if "sprite_masks" in passes:
                    out["sprite_masks"].append(_render(name, sim, ob, s, persp, eye, w, h, mode=5.0, particles=False))
                if "sprite_depth" in passes or "sprite_normal" in passes:
                    box = live._box(ob, sim)
                    hit = _render(name, sim, ob, s, persp, eye, w, h, mode=6.0, particles=False)
                    seen = hit[..., 3] > 0.5
                    if "sprite_depth" in passes:
                        m = np.array(box, np.float32)
                        wp = hit[..., :3] @ m[:3, :3].T + m[:3, 3]
                        dist = (wp - np.array(eye, np.float32)) @ np.array(fwd, np.float32)
                        if seen.any():
                            drange[0], drange[1] = min(drange[0], float(dist[seen].min())), max(drange[1], float(dist[seen].max()))
                        out["sprite_depth"].append(np.stack([dist, dist, dist, seen.astype(np.float32)], axis=-1))
                    if "sprite_normal" in passes:
                        g = _render(name, sim, ob, s, persp, eye, w, h, mode=7.0, particles=False)[..., :3]
                        nm = np.array(box.to_3x3().inverted().transposed(), np.float32)
                        n = -(g @ nm.T)                                   # outward: against the density gradient
                        view = np.stack([n @ np.array(right, np.float32), n @ np.array(up, np.float32), -(n @ np.array(fwd, np.float32))], axis=-1)
                        view /= np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-6)
                        view[~seen] = (0.0, 0.0, 1.0)
                        out["sprite_normal"].append(np.concatenate([0.5 + 0.5 * view, seen[..., None].astype(np.float32)], axis=-1))
                if "sprite_sixway" in passes:
                    maps = []
                    for d in (right, up, fwd, -right, -up, -fwd):        # light towards each side (where the light comes from)
                        live._LIGHT_OVERRIDE[:] = [("SUN", d.normalized(), Vector((1.0, 1.0, 1.0)), Vector(), (-2.0, 0.0))]
                        live._update_light(sim, live._box(ob, sim), s, force=True)
                        lit = _render(name, sim, ob, s, persp, eye, w, h, mode=4.0, particles=False)
                        maps.append(np.clip(_lum(lit) / np.maximum(lit[..., 3], 1e-3), 0.0, 1.0))   # straight: light, not coverage
                    live._LIGHT_OVERRIDE.clear()
                    live._update_light(sim, live._box(ob, sim), s, force=True)
                    alpha = full[..., 3] if full is not None else _render(name, sim, ob, s, persp, eye, w, h)[..., 3]
                    out["sprite_sixway"].append(np.stack([maps[0], maps[1], maps[2], alpha], axis=-1))
                    out["sixway_b"].append(np.stack([maps[3], maps[4], maps[5], np.clip(_lum(flames), 0.0, 1.0)], axis=-1))
        finally:
            live._LIGHT_OVERRIDE.clear()
            wm.progress_end()
            scene.frame_set(frame_before)
            if vol is None and fs.live_follow:                    # the box moved with the fire: put it back, Play starts afresh
                dom.matrix_world = dom_matrix
                live.SIMS.pop(dom.name, None)

        # motion vectors: 0.5 = still, scaled so the fastest motion just fits
        mrange = max(mrange, 1e-4)
        if "sprite_motion" in out:
            out["sprite_motion"] = [np.concatenate([np.clip(0.5 + m[..., :2] / (2.0 * mrange), 0.0, 1.0),
                                                    np.zeros_like(m[..., :1]), m[..., 3:4]], axis=-1) for m in out["sprite_motion"]]
        if "sprite_depth" in out:                               # 0 = nearest .. 1 = farthest point seen in any frame
            lo, span = drange[0], max(drange[1] - drange[0], 1e-6)
            for f in out["sprite_depth"]:
                f[..., :3] = np.clip((f[..., :3] - lo) / span, 0.0, 1.0) * f[..., 3:4] + (1.0 - f[..., 3:4])
        # seamless loop: the first frames fade in from the frames that follow the last one
        for key, seq in out.items():
            for i in range(loop):
                t = i / loop
                seq[i] = seq[count + i] * (1.0 - t) + seq[i] * t
            del seq[count:]
            colour = key in ("sprite_full", "sprite_smoke", "sprite_flames")
            if s.sprite_bloom > 0.0 or s.sprite_vignette > 0.0 or s.sprite_posterize > 1:
                if colour or key in ("sprite_alpha", "sprite_sixway"):
                    seq[:] = [_finish(f, s, colour) for f in seq]
            if straight and colour and s.sprite_format == "OPEN_EXR":     # 8-bit files come out straight on save anyway
                for f in seq:
                    f[..., :3] /= np.maximum(f[..., 3:4], 1e-4)

        base = bpy.path.clean_name(dom.name.replace("_LiveFire", ""))
        ext = {"PNG": ".png", "TARGA": ".tga"}.get(s.sprite_format, ".exr")
        names = {"sprite_full": "full", "sprite_smoke": "smoke", "sprite_flames": "flames", "sprite_alpha": "alpha",
                 "sprite_motion": "motion", "sprite_masks": "masks", "sprite_depth": "depth", "sprite_normal": "normal", "sprite_sixway": "sixway_RTBA", "sixway_b": "sixway_LBFE"}
        written = []
        for key, seq in out.items():
            colour = key in ("sprite_full", "sprite_smoke", "sprite_flames")
            if sheet:
                cols, rows = s.sprite_columns, s.sprite_rows
                img = np.zeros((rows * h, cols * w, 4), np.float32)
                for i, f in enumerate(seq):
                    r, c = divmod(i, cols)
                    y0 = (rows - 1 - r) * h                    # frame 0 at the top left; images start at the bottom row
                    img[y0:y0 + h, c * w:(c + 1) * w] = f
                path = os.path.join(folder, f"{base}_{names[key]}{ext}")
                _save(path, img, s.sprite_format, colour, scene)
                written.append(path)
            else:
                for i, f in enumerate(seq):
                    path = os.path.join(folder, f"{base}_{names[key]}_{i:04d}{ext}")
                    _save(path, f, s.sprite_format, colour, scene)
                written.append(os.path.join(folder, f"{base}_{names[key]}_####{ext}"))
        meta = dict(frames=count, columns=s.sprite_columns if sheet else 1, rows=s.sprite_rows if sheet else count,
                    cell=[w, h], fps=24.0 / s.sprite_step, loop=bool(loop), alpha="straight" if straight else "premultiplied",
                    motion_range_uv=mrange, motion_encoding="rg = 0.5 + uv_per_frame / (2 * motion_range_uv)",
                    sixway="sixway_RTBA: R right, G top, B back, A alpha; sixway_LBFE: R left, G bottom, B front, A flames (Unity VFX Graph)",
                    files=[os.path.basename(p) for p in written])
        with open(os.path.join(folder, f"{base}_sprites.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        s["sprite_last_folder"] = folder
        s["sprite_last_sheet"] = os.path.join(folder, f"{base}_full{ext}") if sheet and "sprite_full" in out else ""
        s["sprite_last_meta"] = [s.sprite_columns, s.sprite_rows, count, w, h, s.sprite_step]
        s["sprite_last_straight"] = straight
        self.report({"INFO"}, f"Saved {len(written)} {'sheets' if sheet else 'sequences'} to {folder}")
        live._redraw()
        return {"FINISHED"}


class SLOPPYFIRE_OT_sprite_folder(bpy.types.Operator):
    bl_idname = "sloppy_fire.sprite_folder"
    bl_label = "Open Folder"
    bl_description = "Open the folder with the exported sprites"

    def execute(self, context):
        folder = context.scene.sloppy_fire.get("sprite_last_folder") or bpy.path.abspath(context.scene.sloppy_fire.sprite_folder)
        if not folder or not os.path.isdir(folder):
            self.report({"ERROR"}, "Nothing exported yet")
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=folder)
        return {"FINISHED"}


class SLOPPYFIRE_OT_sprite_plane(bpy.types.Operator):
    bl_idname = "sloppy_fire.sprite_plane"
    bl_label = "Flipbook Plane"
    bl_description = "Add a plane at the 3D cursor that plays the last exported sheet (Full Image) with the timeline"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.sloppy_fire
        path = s.get("sprite_last_sheet", "")
        if not path or not os.path.isfile(path):
            self.report({"ERROR"}, "Export a sheet with the Full Image pass first")
            return {"CANCELLED"}
        cols, rows, count, w, h, _step = s["sprite_last_meta"]
        ob = _flipbook_plane(context, path, cols, rows, count, w, h, 1, "TF Sprite Flipbook", bool(s.get("sprite_last_straight", True)))
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        return {"FINISHED"}


class SLOPPYFIRE_PT_live_sprites(live._LiveSub, bpy.types.Panel):
    bl_label = "Sprite Export"

    def draw(self, context):
        s = context.scene.sloppy_fire
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        col = layout.column()
        col.prop(s, "sprite_source")
        col.prop(s, "sprite_layout")
        if s.sprite_layout == "SHEET":
            row = col.row(align=True)
            row.prop(s, "sprite_columns")
            row.prop(s, "sprite_rows")
        else:
            col.prop(s, "sprite_count")
        col.prop(s, "sprite_cell")
        col.prop(s, "sprite_first")
        col.prop(s, "sprite_step")
        col.prop(s, "sprite_loop")
        col.prop(s, "sprite_view")
        col.prop(s, "sprite_folder")
        col.prop(s, "sprite_format")
        col.prop(s, "sprite_straight")
        col.prop(s, "sprite_bloom")
        col.prop(s, "sprite_vignette")
        col.prop(s, "sprite_posterize")
        col.label(text="Passes:")
        grid = col.grid_flow(columns=2, align=True)
        for k, _n, _d in PASSES:
            grid.prop(s, k)
        n = s.sprite_columns * s.sprite_rows if s.sprite_layout == "SHEET" else s.sprite_count
        col.label(text=f"{n} frames, sheet {s.sprite_columns * s.sprite_cell} x {s.sprite_rows * s.sprite_cell} px"
                  if s.sprite_layout == "SHEET" else f"{n} images of {s.sprite_cell} px", icon="INFO")
        row = layout.row(align=True)
        row.operator(SLOPPYFIRE_OT_sprite_export.bl_idname, icon="RENDER_ANIMATION")
        row.operator(SLOPPYFIRE_OT_sprite_folder.bl_idname, text="", icon="FILE_FOLDER")
        row.operator(SLOPPYFIRE_OT_sprite_plane.bl_idname, text="", icon="MESH_PLANE")


classes = (SLOPPYFIRE_OT_sprite_export, SLOPPYFIRE_OT_sprite_folder, SLOPPYFIRE_OT_sprite_plane, SLOPPYFIRE_PT_live_sprites)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
