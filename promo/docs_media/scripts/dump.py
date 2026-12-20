import bpy, sys, json
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
s = bpy.context.scene.sloppy_fire
cats = [(i.identifier, i.name) for i in s.bl_rna.properties["live_preset_category"].enum_items]
pre = [(k, v[0], v[1], v[2]) for k, v in live.PRESETS.items()]
json.dump(dict(cats=cats, presets=pre, looks=list(live.LOOKS)), open("/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/docs/presets.json", "w"))
print("DP", len(pre), cats, list(live.LOOKS))
