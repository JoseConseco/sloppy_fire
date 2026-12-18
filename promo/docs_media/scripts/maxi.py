import bpy
w = bpy.context.window
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
with bpy.context.temp_override(window=w, area=area, region=[r for r in area.regions if r.type == "WINDOW"][0]):
    bpy.ops.screen.screen_full_area()
