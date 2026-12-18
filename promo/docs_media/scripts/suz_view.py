import bpy
from mathutils import Vector
win = bpy.context.window
area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
r = area.spaces.active.region_3d
c = Vector((-0.29, -7.1, 0.385))
r.view_location = c + r.view_rotation @ Vector((DX, DY, 0)); r.view_distance = DIST
print("SV ok")
