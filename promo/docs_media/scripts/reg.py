import bpy
w = bpy.context.window
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
print("RG", w.height, [(r.type, r.x, r.y, r.width, r.height) for r in area.regions])
