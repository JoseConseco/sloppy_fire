import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
bpy.context.preferences.view.show_tooltips = False
live._PLAYING.clear()
dom = next(o for o in sc.objects if o.get(live.LIVE_TAG))
live._apply_preset(s, bpy.context); live._PLAYING.clear()
s.live_flame_mode = "RAMP"
sim = live.new_sim(dom, s); live.SIMS[dom.name] = sim
for i in range(96):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
w = bpy.context.window
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
area.spaces.active.show_region_ui = True
for o in bpy.context.selected_objects: o.select_set(False)
cube = bpy.data.objects.get("Cube"); bpy.context.view_layer.objects.active = cube; cube.select_set(True)
print("PAN", s.live_preset, s.live_particles, s.live_particle_rate)
