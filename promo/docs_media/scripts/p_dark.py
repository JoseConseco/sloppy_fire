import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
w = bpy.context.window
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sh = area.spaces.active.shading
sh.background_type = "VIEWPORT"; sh.background_color = (0.035, 0.035, 0.04)
s.live_particles = "NONE"
dom = bpy.data.objects["Cube_LiveFire"]
sim = live.new_sim(dom, s); live.SIMS[dom.name] = sim
for i in range(72):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
for a in w.screen.areas: a.tag_redraw()
print("PD ok")
