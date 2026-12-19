import bpy
sc = bpy.context.scene; sc.frame_start, sc.frame_end = 101, 148; sc.frame_set(101)
print("RG", sc.frame_current)
