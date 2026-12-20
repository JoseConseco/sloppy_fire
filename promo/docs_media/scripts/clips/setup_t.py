import bpy, sys, math
from mathutils import Euler, Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
live._PLAYING.clear()
for d in [o for o in sc.objects if o.get(live.LIVE_TAG)]:
    live.SIMS.pop(d.name, None)
for o in list(sc.objects):
    if o.name not in ("Light", "Camera"): bpy.data.objects.remove(o)
s.live_show_status = False; s.live_timeline_play = False
s.live_preset_category = CAT; s.live_preset = KEY
sc.cursor.location = (0, 0, 0)
for o in bpy.context.selected_objects: o.select_set(False)
bpy.ops.sloppy_fire.live_start()
live._PLAYING.clear()
w = bpy.context.window
with bpy.context.temp_override(window=w, screen=w.screen):
    if w.screen.is_animation_playing: bpy.ops.screen.animation_cancel(restore_frame=False)
dom = next(o for o in sc.objects if o.get(live.LIVE_TAG)); sim = live.SIMS[dom.name]
for i in range(STEPS):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r = sp.region_3d
sp.show_region_ui = False
bb = [dom.matrix_world @ Vector(c) for c in dom.bound_box]
lo = Vector([min(c[i] for c in bb) for i in range(3)]); hi = Vector([max(c[i] for c in bb) for i in range(3)])
r.view_perspective = "PERSP"; r.view_rotation = Euler((math.radians(RX), 0, math.radians(RZ))).to_quaternion()
r.view_location = (lo + hi) / 2 + Vector((0, 0, LIFT)); r.view_distance = (hi - lo).length * DM
for o in bpy.context.selected_objects: o.select_set(False)
print("NP", KEY, [o.name for o in sc.objects], tuple(round(v, 2) for v in dom.dimensions))
sp.overlay.show_cursor = False; sp.overlay.show_text = False
sc.frame_start, sc.frame_end = 1, 250; sc.frame_set(1)
for a in w.screen.areas: a.tag_redraw()
sp.shading.background_type = "VIEWPORT"; sp.shading.background_color = (0.035, 0.035, 0.04)
