import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
sc.frame_start, sc.frame_end = 1, 148; sc.frame_set(1)
s.live_loop = True; s.live_loop_blend = 12; s.live_bake_range = True; s.live_bake_start = 101; s.live_bake_end = 148; s.live_show_bake = True
dom = next(o for o in sc.objects if o.get(live.LIVE_TAG))
print("BL cache", live._cache_dir(dom.name))
w = bpy.context.window
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
with bpy.context.temp_override(window=w, area=area, region=next(r for r in area.regions if r.type == "WINDOW")):
    print("BL start", bpy.ops.sloppy_fire.live_bake("INVOKE_DEFAULT"))
