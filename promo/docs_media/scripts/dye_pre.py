import bpy, math, sys
from mathutils import Euler, Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
live._PLAYING.clear()
w = bpy.context.window
with bpy.context.temp_override(window=w, screen=w.screen):
    if w.screen.is_animation_playing: bpy.ops.screen.animation_cancel(restore_frame=False)
piv = bpy.data.objects["Pivot"]; sim = live.SIMS["Ball0_LiveFire"]
for i in range(PRE):
    piv.rotation_euler.z = 4 * math.pi * (i - PRE) / 72
    bpy.context.view_layer.update()
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
piv.rotation_euler.z = 0.0; bpy.context.view_layer.update()
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r = sp.region_3d
sp.show_region_ui = False; sp.overlay.show_cursor = False; sp.overlay.show_text = False
r.view_perspective = "PERSP"; r.view_rotation = Euler((math.radians(RX), 0, math.radians(RZ))).to_quaternion()
r.view_location = Vector((0, 0, VZ)); r.view_distance = DIST
for o in bpy.context.selected_objects: o.select_set(False)
print("DP ok", area.x, area.y, area.width, area.height)
