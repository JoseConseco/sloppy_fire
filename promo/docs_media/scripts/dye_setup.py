import bpy, math, sys
from mathutils import Euler, Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
live._PLAYING.clear()
for o in list(sc.objects):
    if o.name not in ("Light", "Camera"): bpy.data.objects.remove(o)
s.live_show_status = False
s.live_preset_category = "SMOKE"; s.live_preset = "SMOKE"
piv = bpy.data.objects.new("Pivot", None); sc.collection.objects.link(piv)
cols = [(0.9, 0.12, 0.1), (0.15, 0.3, 0.95), (0.95, 0.85, 0.1)]
sph = []
for k, c in enumerate(cols):
    me = bpy.data.meshes.new("Ball%d" % k)
    import bmesh; bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=0.35); bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    o = bpy.data.objects.new("Ball%d" % k, me); sc.collection.objects.link(o)
    a = 2 * math.pi * k / 3
    o.location = (math.cos(a), math.sin(a), 0.4); o.parent = piv
    o.sloppy_fire_dye = True; o.sloppy_fire_dye_color = c
    sph.append(o)
for o in bpy.context.selected_objects: o.select_set(False)
for o in sph: o.select_set(True)
bpy.context.view_layer.objects.active = sph[0]
s.live_quality = "MID"
bpy.ops.sloppy_fire.live_start()
dom = next(o for o in sc.objects if o.get(live.LIVE_TAG))
print("DS", dom.name, tuple(round(v, 2) for v in dom.location), tuple(round(v, 2) for v in dom.dimensions), s.live_timeline_play, live._PLAYING)
