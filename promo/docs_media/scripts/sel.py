import bpy
o = bpy.data.objects["Cube"]; o.select_set(True); bpy.context.view_layer.objects.active = o
print("SE ok")
