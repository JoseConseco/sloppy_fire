import bpy, bmesh, math
from mathutils import Matrix
me = bpy.data.objects["Cube"].data
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.rotate(bm, verts=bm.verts, matrix=Matrix.Rotation(math.radians(-90), 3, "X"))
bm.to_mesh(me); bm.free(); me.update()
print("RT ok")
