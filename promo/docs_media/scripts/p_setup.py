import bpy, sys, math
from mathutils import Euler, Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
bpy.context.preferences.view.show_tooltips = False
bpy.context.preferences.inputs.use_mouse_continuous = False
live._PLAYING.clear()
w = bpy.context.window
with bpy.context.temp_override(window=w, screen=w.screen):
    if w.screen.is_animation_playing: bpy.ops.screen.animation_cancel(restore_frame=False)
print("PS objs", [o.name for o in sc.objects], list(live.SIMS), s.live_preset, s.live_particles)
dom = next(o for o in sc.objects if o.get(live.LIVE_TAG))
s.live_particles = "NONE"
sim = live.new_sim(dom, s); live.SIMS[dom.name] = sim
for i in range(72):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r = sp.region_3d
sp.show_region_ui = True; sp.overlay.show_cursor = False; sp.overlay.show_text = False
bb = [dom.matrix_world @ Vector(c) for c in dom.bound_box]
lo = Vector([min(c[i] for c in bb) for i in range(3)]); hi = Vector([max(c[i] for c in bb) for i in range(3)])
print("PS box", tuple(round(v,2) for v in lo), tuple(round(v,2) for v in hi), dom.name)
for o in bpy.context.selected_objects: o.select_set(False)
bpy.context.view_layer.objects.active = dom; dom.select_set(True)
ui = next(rg for rg in area.regions if rg.type == "UI")
print("PS ui", ui.width, ui.x, ui.active_panel_category, sp.shading.background_type)
