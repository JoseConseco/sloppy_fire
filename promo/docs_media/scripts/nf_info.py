import bpy
sc = bpy.context.scene; s = sc.sloppy_fire
print("NF", [(o.name, o.type, tuple(round(v,2) for v in o.location), tuple(round(v,2) for v in o.dimensions)) for o in sc.objects])
print("NF", s.live_preset, s.live_follow if hasattr(s,'live_follow') else '', [k for k in type(s).__annotations__ if 'follow' in k], s.live_emit_from)
d = bpy.data.objects.get("Cube_LiveFire"); print("NF dom", d and tuple(round(v,2) for v in d.location), d and tuple(round(v,2) for v in d.dimensions))
