import bpy, sys, numpy as np
from mathutils import Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
s.live_show_status = False
live._PLAYING.clear()
dom = bpy.data.objects["Cube_LiveFire"]
sim = live.new_sim(dom, s)
for i in range(120):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
a = sim.read_scalars(); vis = (a[..., 0] > 0.3) | (a[..., 3] > 0.15)
zs, ys, xs = (np.flatnonzero(vis.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
bb = [Vector(c) for c in dom.bound_box]; lo = Vector([min(c[i] for c in bb) for i in range(3)]); hi = Vector([max(c[i] for c in bb) for i in range(3)])
f = lambda idx, i: lo[i] + (hi[i] - lo[i]) * idx / sim.N[i]
clo = dom.matrix_world @ Vector((f(xs[0], 0), f(ys[0], 1), f(zs[0], 2))); chi = dom.matrix_world @ Vector((f(xs[-1] + 1, 0), f(ys[-1] + 1, 1), f(zs[-1] + 1, 2)))
win = bpy.context.window
area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
r = area.spaces.active.region_3d
r.view_perspective = "PERSP"
r.view_location = (clo + chi) / 2 + Vector((0,0,0))
r.view_distance = (chi - clo).length * 0.75
for o in bpy.context.selected_objects: o.select_set(False)
print("SW", area.x, area.y, area.width, area.height, [round(v, 2) for v in clo], [round(v, 2) for v in chi])
