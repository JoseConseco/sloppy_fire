# the lights of the maintainer's cloud scene (ch3_cloud_cumulus_better.blend): a key light and a fill from the other side
import bpy
from mathutils import Euler
L = bpy.data.objects["Light"]
L.location, L.data.energy = (8.17, 2.35, 5.7), 1111.0
if "Light.001" not in bpy.data.objects:
    f = bpy.data.objects.new("Light.001", bpy.data.lights.new("Light.001", "POINT"))
    bpy.context.scene.collection.objects.link(f)
f = bpy.data.objects["Light.001"]
f.location, f.data.energy = (-15.7, -9.11, 4.92), 1111.0
f.hide_set(False)
