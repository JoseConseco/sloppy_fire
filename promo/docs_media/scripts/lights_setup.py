import bpy, sys, math
from mathutils import Euler, Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
live._PLAYING.clear()
for d in [o for o in sc.objects if o.get(live.LIVE_TAG)]: live.SIMS.pop(d.name, None)
for o in list(sc.objects):
    if o.name != "Camera": bpy.data.objects.remove(o)
s.live_show_status = False; s.live_timeline_play = False
s.live_preset_category = "SMOKE"; s.live_preset = "SMOKE"
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5)); cube = bpy.context.active_object; cube.name = "Cube"
for o in bpy.context.selected_objects: o.select_set(False)
cube.select_set(True); bpy.context.view_layer.objects.active = cube
bpy.ops.sloppy_fire.live_start(); live._PLAYING.clear()
piv = bpy.data.objects.new("LampPivot", None); sc.collection.objects.link(piv)
for name, col, ang, z in (("Blue Lamp", (0.45, 0.65, 1.0), math.pi * 0.75, 1.5), ("Orange Lamp", (1.0, 0.55, 0.15), -math.pi * 0.25, 1.0)):
    ld = bpy.data.lights.new(name, "POINT"); ld.energy = 120.0; ld.color = col; ld.shadow_soft_size = 0.1
    lo = bpy.data.objects.new(name, ld); sc.collection.objects.link(lo)
    lo.location = (0.95 * math.cos(ang), 0.95 * math.sin(ang), z); lo.parent = piv
s.live_scene_lights = True
dom = next(o for o in sc.objects if o.get(live.LIVE_TAG))
sim = live.new_sim(dom, s); live.SIMS[dom.name] = sim
for i in range(96):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
w = bpy.context.window
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r = sp.region_3d
sp.show_region_ui = False; sp.overlay.show_cursor = False; sp.overlay.show_text = False
r.view_perspective = "PERSP"; r.view_rotation = Euler((math.radians(78), 0, math.radians(25))).to_quaternion()
r.view_location = Vector((0, 0, 1.9)); r.view_distance = 7.0
for o in bpy.context.selected_objects: o.select_set(False)
bpy.context.view_layer.objects.active = None
print("LS", dom.name, tuple(round(v, 2) for v in dom.dimensions), s.live_scene_lights)
