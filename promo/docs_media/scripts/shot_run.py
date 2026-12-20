# CFG = dict(file=None (keep scene), preset=None, over={}, code="", steps=0, view=None | (rx, rz) degrees, dist=1.3, shift=(0,0,0),
#            sidebar=None | True | False, overlays=True, select=None (object name), status=False)
import bpy, sys, math, numpy as np
from mathutils import Vector, Euler
CFG = dict(steps=96, view=(82, 28), dist=2.3, shift=(0,0,0.25), dark=True, select='', code='bpy.context.scene.sloppy_fire_psystems.clear(); s.live_particles = "DEBRIS"; s.live_particle_rate = 300.0 if "DEBRIS" != "DEBRIS" else 120.0')
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
s.live_show_status = CFG.get("status", False)
live._PLAYING.clear()
if CFG.get("preset"):
    s.live_preset_category = live.PRESETS[CFG["preset"]][0]; s.live_preset = CFG["preset"]; live._PLAYING.clear()
for k, v in CFG.get("over", {}).items(): setattr(s, k, v)
exec(CFG.get("code", ""))
dom = next((o for o in sc.objects if o.get(live.LIVE_TAG)), None)
win = bpy.context.window
area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r3d = sp.region_3d
if dom is not None and CFG.get("steps", 0) >= 0:
    sim = live.new_sim(dom, s, refit=CFG.get("refit", False))
    for i in range(CFG.get("steps", 0)):
        for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
if CFG.get("view") is not None and dom is not None:
    a = live.SIMS[dom.name].read_scalars(); vis = (a[..., 0] > 0.3) | (a[..., 3] > 0.15)
    if not vis.any(): vis[...] = True
    zs, ys, xs = (np.flatnonzero(vis.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
    sim = live.SIMS[dom.name]
    bb = [Vector(c) for c in dom.bound_box]; lo = Vector([min(c[i] for c in bb) for i in range(3)]); hi = Vector([max(c[i] for c in bb) for i in range(3)])
    f = lambda idx, i: lo[i] + (hi[i] - lo[i]) * idx / sim.N[i]
    if CFG.get("box"): xs, ys, zs = [0, sim.N[0] - 1], [0, sim.N[1] - 1], [0, sim.N[2] - 1]
    clo = dom.matrix_world @ Vector((f(xs[0], 0), f(ys[0], 1), f(zs[0], 2))); chi = dom.matrix_world @ Vector((f(xs[-1] + 1, 0), f(ys[-1] + 1, 1), f(zs[-1] + 1, 2)))
    rx, rz = CFG["view"]
    r3d.view_perspective = "PERSP"; r3d.view_rotation = Euler((math.radians(rx), 0, math.radians(rz))).to_quaternion()
    r3d.view_location = (clo + chi) / 2 + Vector(CFG.get("shift", (0, 0, 0)))
    r3d.view_distance = (chi - clo).length * CFG.get("dist", 1.3)
    sp.lens = 50
if CFG.get("sidebar") is not None: sp.show_region_ui = CFG["sidebar"]
sp.overlay.show_overlays = CFG.get("overlays", True)
if CFG.get("dark") is not None:                       # detail pictures: a dark backdrop (bright sparks vanish on grey)
    if CFG["dark"]:
        sp.shading.background_type = "VIEWPORT"; sp.shading.background_color = (0.035, 0.035, 0.04)
    else:
        sp.shading.background_type = "THEME"
if CFG.get("select") is not None:
    for o in bpy.context.selected_objects: o.select_set(False)
    if CFG["select"]:
        o = bpy.data.objects[CFG["select"]]; o.select_set(True); bpy.context.view_layer.objects.active = o
area.tag_redraw()
print("SH ok", dom.name if dom else None, "area", area.x, area.y, area.width, area.height)
