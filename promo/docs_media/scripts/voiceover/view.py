import bpy
from mathutils import Vector
win = bpy.context.window
area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
r = area.spaces.active.region_3d
r.view_location = Vector((2.0, 1.1, 3.6)); r.view_distance = 21
print("VW ok")
