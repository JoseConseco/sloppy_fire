import bpy, sys
s = bpy.context.scene.sloppy_fire
print("CK", s.live_preset, s.live_jet[:], s.live_jet_rotate, s.sprite_cell, type(s).__name__)
print("CK panels", sorted(c.bl_label for c in bpy.types.Panel.__subclasses__() if getattr(c, "bl_category", "") == "Sloppy Fire"))
print("CK ops", hasattr(bpy.ops.sloppy_fire, "make_fire"), [k for k in sys.modules if k.startswith("bl_ext.user_default.sloppy_fire")])
