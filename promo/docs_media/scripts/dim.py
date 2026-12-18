import bpy
o = bpy.data.objects["Cube"]; me = o.data
import numpy as np
co = np.array([v.co[:] for v in me.vertices])
print("DM dims", o.dimensions[:], "min", co.min(0).round(2), "max", co.max(0).round(2), "mean", co.mean(0).round(2))
