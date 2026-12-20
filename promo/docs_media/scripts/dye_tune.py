import bpy, math
s = bpy.context.scene.sloppy_fire
print("DT before", s.live_smoke_density, s.live_smoke_amount, s.live_buoyancy, s.live_vorticity, s.live_look)
s.live_smoke_density = 1.2
for k in range(3):
    o = bpy.data.objects["Ball%d" % k]; a = 2 * math.pi * k / 3
    o.location = (1.3 * math.cos(a), 1.3 * math.sin(a), 0.4)
print("DT ok")
