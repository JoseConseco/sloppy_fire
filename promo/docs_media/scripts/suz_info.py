import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
print("SI", [(o.name, o.type, tuple(round(v,2) for v in o.location), tuple(round(v,2) for v in o.rotation_euler)) for o in sc.objects])
print("SI", s.live_preset, s.live_jet[:], s.live_jet_rotate, s.live_substeps, s.live_speed, sc.frame_start, sc.frame_end, sc.render.fps, s.live_timeline_play)
