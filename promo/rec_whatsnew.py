"""Narrated 'What's new in Sloppy Fire 0.3' video (about 50 s).

Run against the agent's nested Blender (add-on enabled, 1280 x 692 window):
    BL_AGENT_PORT=N python3 -I promo/rec_whatsnew.py OUT.mp4
Scenes come from promo/whatsnew_scenes.py. Every video frame steps the live fires once (and the timeline, in the
Follow scene), so the fire moves at about real speed whatever Blender's speed is (stop motion)."""

import sys

sys.path.insert(0, "/home/bartosz/.agents/skills/blender-voiceover-video/scripts")
from voiceover import VoiceRecorder  # noqa: E402

SCENES = "/home/bartosz/Projekty/sloppy_fire/promo/whatsnew_scenes.py"
PICTURE = (890, 210)          # the preset picture in the sidebar
BONFIRE = (474, 305)          # its tile in the gallery popup
AWAY = (640, 600)

STEP = """import sys, bpy
L = sys.modules["bl_ext.user_default.sloppy_fire.live"]
if bpy.app.timers.is_registered(L._tick): bpy.app.timers.unregister(L._tick)
L._PLAYING.clear()
sc = bpy.context.scene; s = sc.sloppy_fire
if bpy.app.driver_namespace.get("tf_rec_frames"): sc.frame_set(sc.frame_current + 1)
for n in list(L.SIMS): L.SIMS[n].step(s, 1 / 24)
L._redraw()"""


class LiveRecorder(VoiceRecorder):
    live = True

    def frame(self):
        if self.live:
            self.run(STEP)
        super().frame()


def scene(name):
    r.run(f"exec(open({SCENES!r}).read()); scene_{name}(); agent.sidebar(True, tab='Sloppy Fire')")


r = LiveRecorder(sys.argv[1], crop=(0, 26, 1046, 670))
r.run("import bpy; p = bpy.context.preferences; p.inputs.use_mouse_continuous = False; "
      "p.view.show_tooltips_python = False; p.view.smooth_view = 0")
scene("intro")
r.move(*AWAY, frames=1)
r.hold(2)

r.say("Sloppy Fire zero point three adds a lot to the live GPU fire. Here is a quick tour.")
r.hold(40)
r.orbit(25, frames=16, pause=0.3)
r.hold(50)

r.say("Presets now have pictures. Click the picture to see the whole category.")
r.move(*PICTURE, frames=14)
r.click()
r.hold(26)
r.move(*BONFIRE, frames=14)
r.hold(6)
r.click()
r.move(*AWAY, frames=10)
r.hold(60)

scene("dye")
r.say("Each emitter can colour its own smoke. Where two plumes meet, the colours mix.")
r.hold(115)

scene("follow")
r.say("Follow Emitters moves the box with a moving fire, so the smoke trails behind it.")
r.hold(118)

scene("particles")
r.say("A fire can now have up to four particle systems. Here: sparks, embers and ash.")
r.hold(130)

scene("eddies")
r.say("Force objects stir the flow. These eddies swirl the smoke as it rises.")
r.hold(112)

scene("pixel")
r.say("New look options, like Pixelate, for a retro style.")
r.hold(80)

scene("intro")
r.say("There is more: baked playback, volume filters, and sprite sheets for game engines. It is all in the docs.")
r.hold(60)
r.orbit(-25, frames=16, pause=0.3)
r.hold(50)
r.wait_speech()
r.hold(16)
r.save()
