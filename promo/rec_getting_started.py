"""Narrated 'Getting started' video for the docs.

Run inside a nested session prepared by the setup in this folder's README (Suzanne at the origin, nothing selected,
sidebar closed on the Item tab, add-on enabled, scene.turbo_fire.resolution = 40):
    BL_AGENT_PORT=N python3 -I promo/rec_getting_started.py OUT.mp4
Panel coordinates are window pixels of the default 1280 x 692 session window (read from screenshots).
"""

import sys

sys.path.insert(0, "/home/bartosz/.agents/skills/blender-voiceover-video/scripts")
from voiceover import VoiceRecorder  # noqa: E402

TAB_TF = (1028, 559)  # "TF" sidebar tab
STYLE = (936, 123)
MAKE_FIRE = (899, 258)
SWIRL = (936, 191)  # after Make Fire
BRIGHTNESS = (936, 261)
REMOVE = (890, 443)
PLAY = (490, 639)  # timeline Play button (Space is Search in the user keymap)
SUZANNE = (500, 420)
END_FRAME = 64

STEP = "import bpy; bpy.context.scene.frame_set({f})"
CANCEL = "import bpy\nif bpy.context.screen.is_animation_playing: bpy.ops.screen.animation_cancel(restore_frame=False)"

r = VoiceRecorder(sys.argv[1], crop=(0, 26, 1046, 670))
r.run("import bpy; p = bpy.context.preferences; p.inputs.use_mouse_continuous = False; p.view.show_tooltips_python = False; p.view.smooth_view = 0; bpy.context.scene.frame_set(1)")
r.move(620, 250, frames=1)
r.hold(2)


def play(f_from, f_to):
    for f in range(f_from, f_to + 1):
        r.run(STEP.format(f=f))
        r.frame()


def drag(x, y, dx, frames=14):
    r.move(x, y, frames=10)
    r.down()
    r.move(x + dx, y, frames=frames)
    r.up()


r.say("This is Turbo Fire. It sets any mesh on fire, with one click.")
r.orbit(25, frames=14, pause=0.2)

r.say("Select the object that should burn.")
r.move(*SUZANNE, frames=14)
r.click('right')  # the user's keymap: right click selects

r.say("Open the sidebar with N, and go to the Turbo Fire tab.")
r.key("n")
r.hold(4)
r.move(*TAB_TF, frames=16)
r.click()

r.say("Pick the style. Fire and smoke is the default.")
r.move(890, 123, frames=16)
r.hold(10)
r.move(650, 300, frames=10)

r.say("Click Make Fire.")
r.move(*MAKE_FIRE, frames=12)
r.click()
r.move(650, 300, frames=8)  # the panel changes under the pointer: no tooltip
r.hold(4)

r.say("Turbo Fire adds a box around the object, the fire domain. Numpad period shows all of it.")
r.focus(frames=16)
r.orbit(-20, frames=14, pause=0.3)

r.say("Click Play in the timeline. The fire is simulated while it plays.")
r.move(*PLAY, frames=16)
r.click()
r.run(CANCEL)
play(2, END_FRAME)

r.say("The panel now edits this fire. More flame swirl makes it wilder. The simulation starts again.")
drag(*SWIRL, 330)
r.move(650, 300, frames=8)
r.run(STEP.format(f=1))
play(2, END_FRAME)

r.say("And here you can make the flames brighter.")
drag(*BRIGHTNESS, 105)
r.move(650, 300, frames=8)
r.hold(6)

r.say("To start again, click Remove Fire. The object is back to normal.")
r.move(*REMOVE, frames=12)
r.click()
r.move(650, 300, frames=8)
r.wait_speech()
r.hold(40)
r.save()
