import bpy, sys
sp = sys.modules["bl_ext.user_default.sloppy_fire.sprites"]
s = bpy.context.scene.sloppy_fire
for k, _n, _d in sp.PASSES: setattr(s, k, True)
s.sprite_layout = "SHEET"; s.sprite_columns = 1; s.sprite_rows = 1; s.sprite_cell = 384; s.sprite_first = 70
s.sprite_folder = "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/docs/sprites/"; s.sprite_format = "PNG"
r = bpy.ops.sloppy_fire.sprite_export()
import os; print("SPR", r, sorted(os.listdir("/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/docs/sprites")))
