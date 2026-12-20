"""Narrated 'Live GPU Fire' video for the docs.

Run inside a nested session prepared by rec_live_setup.py (log pile, nothing selected, sidebar on the Sloppy Fire tab):
    BL_AGENT_PORT=N python3 -I promo/rec_live.py OUT.mp4
The live fire is stepped once per video frame (1/24 s of simulation per 1/20 s of video: about real time), so the
recording does not run faster than the simulation would on screen. Coordinates: window pixels of the 1280 x 692 window.
"""

import sys

sys.path.insert(0, "/home/bartosz/.agents/skills/blender-voiceover-video/scripts")
from voiceover import VoiceRecorder  # noqa: E402

LOGS = (505, 445)
CATEGORY = (936, 123)
PRESET = (936, 145)
QUALITY = (920, 170)
START = (900, 241)
BAKE = (890, 245)
MENU_X = 910
CAT_ITEM = {"FIRE": 146, "EXPLOSION": 168, "SMOKE": 190, "JET": 212, "MAGIC": 234}
PRESET_ITEM = {"CAMPFIRE": 168, "BONFIRE": 190}
RENDERED = (969, 37)
AWAY = (650, 300)

STEP = """import sys, bpy
L = sys.modules["bl_ext.user_default.sloppy_fire.live"]
if bpy.app.timers.is_registered(L._tick): bpy.app.timers.unregister(L._tick)
s = bpy.context.scene.sloppy_fire
for n in list(L._PLAYING):
    if n in L.SIMS: L.SIMS[n].step(s, 1 / 24)
L._redraw()"""


class LiveRecorder(VoiceRecorder):
    live = False

    def frame(self):
        if self.live:
            self.run(STEP)
        super().frame()


r = LiveRecorder(sys.argv[1], crop=(0, 26, 1046, 670))
r.run("import bpy; bpy.context.scene.frame_set(1)")
r.move(*AWAY, frames=1)
r.hold(2)


def pick_category(key):
    r.move(*CATEGORY, frames=12)
    r.click()
    r.hold(4)
    r.move(MENU_X, CAT_ITEM[key], frames=8)
    r.click()
    r.move(*AWAY, frames=8)


r.say("This is the live mode of Sloppy Fire. The fire runs on your graphics card, right in the viewport. You see it at once, with no baking.")
r.orbit(25, frames=14, pause=0.2)

r.say("Select the object that should burn.")
r.move(*LOGS, frames=14)
r.click("right")  # the user's keymap: right click selects

r.say("In the Sloppy Fire tab, pick a category, and a preset. There are fifty of them.")
r.move(*CATEGORY, frames=14)
r.click()
r.hold(16)
r.key("esc")
r.move(*PRESET, frames=8)
r.click()
r.hold(16)
r.move(MENU_X, PRESET_ITEM["CAMPFIRE"], frames=8)
r.click()
r.move(*AWAY, frames=8)

r.say("Quality sets the size of the grid. Mid is a good start.")
r.move(*QUALITY, frames=12)
r.hold(14)

r.say("Click Live GPU Fire. The fire starts burning right away.")
r.move(*START, frames=12)
r.click()
r.live = True
r.move(*AWAY, frames=8)
r.hold(70)

r.say("Pick another preset, and the fire starts again with the new look. This is a fireball, with sparks.")
pick_category("EXPLOSION")
r.hold(70)

r.say("A blue gas flame, from the magic presets.")
pick_category("MAGIC")
r.hold(40)

r.say("Back to the campfire. The panels below hold every setting: the forces, the colours, and the sparks and embers.")
pick_category("FIRE")
r.hold(50)

r.say("When you like it, click Bake to VDB. It saves every frame of the scene as a volume, together with the sparks.")
r.move(*BAKE, frames=12)
r.click()
r.live = False
r.move(*AWAY, frames=8)
r.hold(50)

r.say("The baked fire is a normal volume object. It renders in Eevee and in Cycles.")
r.move(*RENDERED, frames=14)
r.click()
r.move(*AWAY, frames=10)
for f in range(1, 49):
    r.run(f"import bpy; bpy.context.scene.frame_set({f})")
    r.frame()
r.wait_speech()
r.hold(30)
r.save()
