import bpy, math, time
from mathutils import Euler, Vector
sc = bpy.context.scene
o = bpy.data.objects["Cube"]
for x in bpy.context.selected_objects: x.select_set(False)
o.select_set(True); bpy.context.view_layer.objects.active = o
r = bpy.ops.sloppy_fire.make_fire()
t = time.time()
for f in range(1, 46): sc.frame_set(f)
win = bpy.context.window
area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
r3 = area.spaces.active.region_3d
r3.view_rotation = Euler((math.radians(78), 0, math.radians(28))).to_quaternion()
r3.view_location = Vector((1.4, 0.7, 3.2)); r3.view_distance = 16
print("MF", r, round(time.time() - t, 1), [x.name for x in bpy.context.selected_objects])
