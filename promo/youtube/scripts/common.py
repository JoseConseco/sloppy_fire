import sys
sys.path.insert(0, "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt")
from lib import rec          # noqa: E402,F401
from lines_rest import L     # noqa: E402,F401

CAMPFIRE = ('reset(); s.live_quality = "MID"; c = bpy.data.objects["Cube"]; c.sloppy_fire_dye = False; s.live_jet_rotate = False; '
            'start("FIRE", "CAMPFIRE", sel=("Cube",), n=60); view(78, 34, (0.55, -0.25, 1.85), 10.5); sp.show_region_ui = True; '
            'next(x for x in area.regions if x.type == "UI").active_panel_category = "Sloppy Fire"; '
            'bpy.ops.sloppy_fire.ramp_preset_apply(kind="flame", name="Fire", builtin=True)')
