import bpy, math
from mathutils import Euler, Vector
w = bpy.context.window
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r = sp.region_3d
r.view_perspective = "PERSP"; r.view_rotation = Euler((math.radians(80), 0, math.radians(28))).to_quaternion()
r.view_location = Vector((1.6, -0.7, 2.4)); r.view_distance = 13.0
for o in bpy.context.selected_objects: o.select_set(False)
bpy.context.view_layer.objects.active = None
for a in w.screen.areas: a.tag_redraw()
