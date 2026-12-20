import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
s = bpy.context.scene.sloppy_fire
dom = bpy.data.objects["Cube_LiveFire"]
live._PLAYING.clear()
sim = live.new_sim(dom, s, refit=True)
for i in range(20): sim.step(s, 1/96)
print("C2 ok", sim.N, live._cache_dir("x"), live._world_bounds([bpy.data.objects["Cube"]]))
