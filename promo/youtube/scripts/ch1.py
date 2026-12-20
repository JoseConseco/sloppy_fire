"""Chapter: intro - six presets, sidebar closed, the view slowly circling, while the voice says what Sloppy Fire is"""
import sys
sys.path.insert(0, "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt")
from lib import rec   # noqa: E402

SHOTS = [("FIRE", "INFERNO", 70, 74, 1.0, "This is Sloppy Fire, a free add-on for Blender."),
         ("EXPLOSION", "MUSHROOM", 0, 80, 0.95, "It simulates fire, smoke, explosions, magic and clouds on your graphics card, right in the viewport."),
         ("MAGIC", "ARCANE_VORTEX", 90, 68, 1.0, "You see the fire at once, and every change shows while it burns."),
         ("FIRE", "FIRE_TORNADO", 100, 80, 1.3, "When you like it, you bake it to OpenVDB, and render it in Cycles or EEVEE. Or you export sprite sheets for games."),
         ("JET", "DRAGON", 40, 76, 0.9, "In this video, I'll show you how to install it, how to make your first fire, and what all the panels do."),
         ("MAGIC", "ENERGY_BALL", 70, 76, 1.2, None)]

r = rec("ch1")
for i, (cat, key, warm, rx, dm, line) in enumerate(SHOTS):
    r.bl(f'reset(); bpy.data.objects["Cube"].hide_set(True); start("{cat}", "{key}", n={warm}); select(); sp.show_region_ui = False; sp.overlay.show_cursor = False')
    r.frame_box(frames=1, rx=rx, rz=30, dm=dm, shift=0.0)
    if i == 0:
        r.move(1918, 1031, frames=1)
    if line:
        r.say(line)
    r.spin(max(100, r.speech_end - r.n + 10))
r.bl('sp.overlay.show_cursor = True')
r.save(end_hold=0.3)
