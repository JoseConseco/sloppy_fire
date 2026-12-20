import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
live._PLAYING.clear()
dom = next((x for x in sc.objects if x.get(live.LIVE_TAG)), None)
if dom:
    for x in bpy.context.selected_objects: x.select_set(False)
    bpy.context.view_layer.objects.active = dom; dom.select_set(True)
    bpy.ops.sloppy_fire.live_remove()
for x in list(sc.objects):
    if x.name not in ("Cube", "Light", "Camera"):
        bpy.data.objects.remove(x)
for x in bpy.context.selected_objects: x.select_set(False)
bpy.context.view_layer.objects.active = None
s.live_preset_category = "FIRE"; s.live_preset = "CAMPFIRE"
sc.frame_set(1)
print("RS ok", [o.name for o in sc.objects], s.live_timeline_play)
