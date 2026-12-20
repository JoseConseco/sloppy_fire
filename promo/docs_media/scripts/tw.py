import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
dom = next(o for o in sc.objects if o.get(live.LIVE_TAG))
vx = next(o for o in sc.objects if o.name.endswith("Vortex")); rg = next(o for o in sc.objects if o.name.endswith("Ring"))
vx.field.strength = VS; vx.field.falloff_power = 0.0; vx.field.use_max_distance = True; vx.field.distance_max = VP; rg.sloppy_fire_force.strength = RS
sim = live.new_sim(dom, s)
for i in range(96):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
print("TW ok")
