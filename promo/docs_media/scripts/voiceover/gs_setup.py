import bpy, math, sys
from mathutils import Euler, Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
for o in list(sc.objects):
    if o.name.startswith("Cube_"): bpy.data.objects.remove(o)
for o in bpy.context.selected_objects: o.select_set(False)
bpy.context.view_layer.objects.active = None
s.live_preset_category = "FIRE"; s.live_preset = "CAMPFIRE"; s.live_show_status = False
sc.frame_set(1)
bpy.context.preferences.view.show_tooltips_python = False
bpy.context.preferences.inputs.use_mouse_continuous = False
win = bpy.context.window
area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r = sp.region_3d
sp.show_region_ui = True
r.view_perspective = "PERSP"; r.view_rotation = Euler((math.radians(80), 0, math.radians(28))).to_quaternion()
r.view_location = Vector((1.25, 0.65, 2.1)); r.view_distance = 13.5
print("GS ok", [o.name for o in sc.objects])
