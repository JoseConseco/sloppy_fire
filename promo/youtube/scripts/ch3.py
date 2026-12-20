"""Chapter: the presets (an emitter made for you, one preset of each category, switched while it burns)"""
import sys
sys.path.insert(0, "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt")
from lib import rec   # noqa: E402

HERE_LIGHTS = "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt/cloud_lights.py"
RESTORE = 'L = bpy.data.objects["Light"]; L.location, L.data.energy = (5.47, 0.4, 5.31), 1000.0; f = bpy.data.objects.get("Light.001"); f and bpy.data.objects.remove(f)'
CAT_Y = dict(FIRE=144, EXPLOSION=166, SMOKE=189, JET=211, MAGIC=234, CLOUD=255, LIQUID=277)


def tile(i):
    return 1270 + 80 * (i % 8), 305 + 100 * (i // 8)


def category(c):
    r.move(1782, 122, frames=14); r.hold(2); r.click(); r.hold(8)
    r.move(1725, CAT_Y[c], frames=10); r.hold(3); r.click(); r.hold(3)


def gallery(i):
    r.move(1718, 208, frames=10); r.hold(2); r.click(); r.hold(8)
    r.move(*tile(i), frames=14); r.hold(4); r.click(); r.hold(2)


r = rec("ch3")
r.bl('L = bpy.data.objects["Light"]; L.location, L.data.energy = (5.47, 0.4, 5.31), 1000.0; f = bpy.data.objects.get("Light.001"); f and bpy.data.objects.remove(f)')
r.bl('reset(); s.live_preset_category = "FIRE"; s.live_preset = "BONFIRE"; s.live_quality = "MID"; '
     'view(78, 34, (0.55, -0.25, 1.85), 10.5); sp.show_region_ui = True; bpy.data.objects["Cube"].hide_set(True); '
     'next(x for x in area.regions if x.type == "UI").active_panel_category = "Sloppy Fire"')
r.move(900, 520, frames=1); r.hold(6)
r.say("Now the presets. There are a hundred and seventeen of them, in seven categories.")
r.move(1782, 122, frames=16); r.hold(2); r.click(); r.hold(40)
r.move(1725, CAT_Y["FIRE"], frames=10); r.hold(2); r.click(); r.hold(2)
r.say("This time nothing is selected. Then Live GPU Fire makes a new emitter at the 3D cursor, in a shape that suits the preset.")
r.move(1718, 346, frames=16); r.hold(4); r.click()
r.move(1180, 600, frames=16); r.hold(4); r.frame_box(frames=16)
r.say("Here is the Bonfire. You can switch presets while the fire burns.", wait=True)
r.hold(24)

r.say("Explosions start with a blast. Cook-Off has seven bursts, one after another.")
category("EXPLOSION"); gallery(8)
r.move(1180, 600, frames=12); r.hold(6); r.frame_box(frames=16, dm=1.15)
r.hold(90)

r.say("Smoke and Steam has smoke plumes, steam and dust, and this Dry Ice Fog that pours out of a bowl.")
category("SMOKE"); gallery(12)
r.move(1180, 600, frames=12); r.hold(6); r.frame_box(frames=16, dm=1.0, rx=70)
r.hold(80)

r.say("Jets blow the fire out of the emitter, like this Rocket Engine.")
category("JET")
r.move(1180, 600, frames=12); r.hold(6); r.frame_box(frames=16, dm=1.05)
r.hold(16); r.frame_box(frames=14, dm=1.1)
r.hold(50)

r.say("Magic has coloured fire, orbs, portals and vortices. Some of them bring their own force fields, like this Magic Portal.")
category("MAGIC"); gallery(12)
r.move(1180, 600, frames=12); r.hold(6); r.frame_box(frames=16, dm=1.1, rx=70)
r.hold(90)

r.say("Clouds grow into soft, puffy shapes.")
category("CLOUD")
r.bl(open(HERE_LIGHTS).read())                     # the lights of the maintainer's cloud scene, for this shot only
r.move(1180, 600, frames=12); r.hold(6); r.frame_box(frames=16, dm=1.0)
r.hold(120)
r.bl(RESTORE)

r.say("And Liquids imitate ink, paint and lava, with a heavy fluid that falls and spreads.")
category("LIQUID"); gallery(13)
r.move(1180, 600, frames=12); r.hold(6); r.frame_box(frames=16, dm=1.1)
r.hold(16); r.frame_box(frames=14, dm=1.1)
r.hold(40)

r.say("A preset is only a start. The panels below change everything, and this button brings the preset back.")
r.move(1866, 144, frames=30); r.hold(30)
r.save(end_hold=0.5)
