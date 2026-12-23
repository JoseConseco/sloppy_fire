"""Cloud preset pictures in the maintainer's cloud scene (its two point lights, Scene Lights on, Daylight look, the dark viewport).

Dev tool, in the agent's nested Blender session with a COPY of the scene open (ch3_cloud_cumulus_better.blend: an emitter called
"Cloud Puffs", the live fire on it):
    python3 agent_exec.py --file promo/cloud_thumbs.py                 # prepares the window once (one big viewport, no overlays)
then for every key two calls (the viewport redraws between them), the key set in os.environ INSIDE Blender (agent_exec does not
pass the shell's environment): TF_KEY=CUMULUS -> applies + simulates + frames; TF_SHOT=CUMULUS -> screenshot -> thumbs/CUMULUS.png.
promo/cloud_thumbs.sh runs the whole loop."""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector

live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
OUT = os.environ.get("TF_THUMBS_OUT") or os.path.join(os.path.dirname(live.__file__), "thumbs")
SIZE = 160
STEPS = int(os.environ.get("TF_THUMBS_STEPS", "120"))   # 5 s: the moment the maintainer picked in the scene (frame ~120)
PUFFY_KEYS = ("CUMULUS", "CRISP_CUMULUS", "ERODED_CLOUD", "STORM_FRONT")   # the puffs swell and settle: the picked moment, not later
TURN = dict(STORM_FRONT=60.0, CONTRAIL=65.0)            # long shapes: seen from the side (degrees around Z)
FILL = 1.4                                              # the cloud's share of the viewport's height (the shot crops it again)


def view3d():
    w = bpy.context.window_manager.windows[0]
    a = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    return w, a, next(r for r in a.regions if r.type == "WINDOW")


def prepare():
    w, a, r = view3d()
    sp = a.spaces.active
    sp.show_region_ui = sp.show_region_toolbar = sp.show_region_header = False
    ov = sp.overlay                                  # overlays stay on (the live fire is drawn as one), their parts go
    ov.show_overlays = True
    for k in ("show_floor", "show_axis_x", "show_axis_y", "show_axis_z", "show_cursor", "show_extras", "show_outline_selected",
              "show_object_origins", "show_text", "show_stats", "show_annotation", "show_relationship_lines", "show_wireframes",
              "show_bones", "show_ortho_grid", "show_viewer_attribute"):
        if hasattr(ov, k):
            setattr(ov, k, False)
    ov.wireframe_opacity = 0.0                       # the domain's box wire (hiding the domain would hide its fire too)
    ov.show_overlays = False                         # the rest (a light's guide line crossed the cloud); the live fire still draws
    for o in bpy.context.selected_objects:
        o.select_set(False)
    sp.show_gizmo = False
    if len(w.screen.areas) > 1:
        with bpy.context.temp_override(window=w, area=a, region=r):
            bpy.ops.screen.screen_full_area()
    bpy.context.preferences.view.show_tooltips_python = False
    print("prepared")


def simulate(key):
    dom = next(o for o in bpy.data.objects if o.get(live.LIVE_TAG))
    s = live.fire_settings(dom)                          # the fire's own settings, not the scene's
    live.psystems_of(s).clear()
    s.live_preset_category = "CLOUD"
    live.apply_preset(s, key)                            # applies it, reshapes the emitter, restarts
    if dom.get(live.LIVE_TAG + "_manual_box"):
        del dom[live.LIVE_TAG + "_manual_box"]
    sim = live.new_sim(dom, s, refit=True)
    live._ensure_draw_handler()                          # normally made by Play / Start: draws the paused fire too
    if getattr(live, "_STATUS_HANDLE", None) is not None:  # no "paused, step N" text in the corner of the picture
        bpy.types.SpaceView3D.draw_handler_remove(live._STATUS_HANDLE, "WINDOW")
        live._STATUS_HANDLE = None
    live._PLAYING.clear()
    steps = STEPS if key in PUFFY_KEYS or os.environ.get("TF_THUMBS_STEPS") else 300   # sheets, towers, fog: 12.5 s to grow
    for _ in range(steps):
        for _k in range(s.live_substeps):
            sim.step(s, 1.0 / 24.0 * s.live_speed / s.live_substeps)
    a = sim.read_scalars()
    dens = a[..., 0]
    vis = dens > max(0.03 / s.live_smoke_density, dens.max() * 0.25)   # thin haze all over the box does not count
    n = sim.N
    box = live._box(dom, sim)
    if vis.any():
        zs, ys, xs = (np.flatnonzero(vis.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
        lo = box @ Vector((xs[0] / n[0], ys[0] / n[1], zs[0] / n[2]))
        hi = box @ Vector(((xs[-1] + 1) / n[0], (ys[-1] + 1) / n[1], (zs[-1] + 1) / n[2]))
    else:
        lo, hi = box @ Vector((0, 0, 0)), box @ Vector((1, 1, 1))
    _w, _a, r = view3d()
    r3 = r.data
    r3.view_perspective = "PERSP"
    q = bpy.app.driver_namespace.setdefault("tf_cloud_view", r3.view_rotation.copy())   # the scene's own view
    r3.view_rotation = Quaternion((0.0, 0.0, 1.0), math.radians(TURN.get(key, 0.0))) @ q
    r3.view_location = (lo + hi) * 0.5
    radius = (hi - lo).length * 0.5
    lens = _a.spaces.active.lens
    # the side of the square picture = the region's height: the ball around the cloud fills FILL of it
    tan_half = 18.0 / lens * min(1.0, r.height / r.width)   # the sensor (36 mm) spans the longer side: the height's half angle
    r3.view_distance = radius / tan_half / FILL
    live._redraw()
    print("SIM", key, steps, tuple(round(v, 2) for v in lo), tuple(round(v, 2) for v in hi))


def shot(key):
    w, a, r = view3d()
    tmp = os.path.join(bpy.app.tempdir or "/tmp", "tf_cloud_shot.png")
    with bpy.context.temp_override(window=w, screen=w.screen):
        bpy.ops.screen.screenshot(filepath=tmp, check_existing=False)
    img = bpy.data.images.load(tmp, check_existing=False)
    try:
        W, H = img.size
        px = np.empty(W * H * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(H, W, 4)
        reg = px[r.y:r.y + r.height, r.x:r.x + r.width, :3]
        bg = np.median(reg[:8], axis=(0, 1))                                  # the background colour (bottom rows)
        cloud = np.abs(reg - bg).max(-1) > 0.06
        cloud[:60] = False                                                    # the "paused" status text at the bottom left
        ys, xs = np.nonzero(cloud)
        if len(xs):
            cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
            side = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.18) + 8
        else:
            cx, cy, side = r.width // 2, r.height // 2, r.height
        side = min(side, r.height, r.width)
        x0 = min(max(cx - side // 2, 0), r.width - side) + r.x
        y0 = min(max(cy - side // 2, 0), r.height - side) + r.y
        crop = np.ascontiguousarray(px[y0:y0 + side, x0:x0 + side])
        out = bpy.data.images.new("tf_cloud_thumb", side, side)
        out.pixels.foreach_set(crop.ravel())
        out.scale(SIZE, SIZE)
        out.filepath_raw = os.path.join(OUT, f"{key}.png")
        out.file_format = "PNG"
        out.save()
        bpy.data.images.remove(out)
    finally:
        bpy.data.images.remove(img)
    print("THUMB", key, os.path.join(OUT, f"{key}.png"))


if os.environ.get("TF_KEY"):
    simulate(os.environ["TF_KEY"])
elif os.environ.get("TF_SHOT"):
    shot(os.environ["TF_SHOT"])
else:
    prepare()
