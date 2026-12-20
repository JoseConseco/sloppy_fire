'''Getting Started video: select, preset gallery, Live GPU Fire, another preset, the panels, Bake.
While the fire burns every recorded frame first runs one simulation step (sloppy_fire.live_step = one frame), so the fire plays at
about real speed (20 fps video, 24 fps sim) and never freezes while a line is spoken.'''
import os
import sys
sys.path.insert(0, '/home/bartosz/.agents/skills/blender-voiceover-video/scripts')
from voiceover import VoiceRecorder, send   # noqa: E402

STEP = '''
import bpy
w = bpy.context.window_manager.windows[0]
with bpy.context.temp_override(window=w, screen=w.screen):
    if w.screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)
    bpy.ops.sloppy_fire.live_step()
'''


class Burning(VoiceRecorder):
    burning = False

    def frame(self):
        if self.burning:
            send('execute_code', {'code': STEP}, port=self.port)
        super().frame()

    def still(self, frames):
        if self.burning:
            return self.hold(frames)
        return super().still(frames)


OUT = sys.argv[1]
r = Burning(OUT, crop=(0, 26, 1568, 960), model='qwen3_tts', width=1280)
r.run(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reset.py')).read())

r.move(560, 520, frames=1); r.hold(4)
r.say("Select the mesh that should burn.")
r.move(690, 690, frames=14); r.click('right'); r.hold(4)
r.say("In the Sloppy Fire tab, click the picture to see the presets.")
r.move(1326, 210, frames=22); r.hold(2); r.click(); r.hold(6)
r.say("Pick one. Here, a bonfire.")
r.move(997, 310, frames=12); r.hold(4); r.click(); r.hold(3)
r.move(1326, 347, frames=12)
r.say("Click Live GPU Fire. The fire burns at once, right in the viewport.")
r.hold(4); r.click()
r.burning = True
r.move(900, 560, frames=20)
r.say("You can change it while it burns. Pick another preset, for example, Inferno.")
r.move(1326, 210, frames=18); r.hold(2); r.click(); r.hold(8)
r.move(918, 410, frames=14); r.hold(4); r.click(); r.hold(4)
r.move(1000, 600, frames=16)
r.say("The panels below change the fire while it plays.")
r.move(1300, 500, frames=10); r.move(1300, 900, frames=30)
r.say("To render it, click Bake to VDB.")
r.move(1333, 350, frames=22); r.hold(10)
r.save(end_hold=0.6)
