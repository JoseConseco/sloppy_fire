"""tf_particles.mp4: Bonfire (scenes/nice_fire.blend) burning while the particle kinds are picked one by one in the Particles panel.
Viewport maximised, sidebar widened to ~470 px, only the Particles panel open, tooltips off: like rec_looks.py"""
import sys
sys.path.insert(0, '/home/bartosz/.agents/skills/blender-docs-maker/scripts')
from record import Recorder, send

STEP = '''
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
s = bpy.context.scene.sloppy_fire
sim = live.SIMS["Cube_LiveFire"]
for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''


class Burning(Recorder):
    def frame(self):
        send('execute_code', {'code': STEP}, port=self.port)
        super().frame()


r = Burning(sys.argv[1], crop=(0, 26, 1920, 1030), width=1280)
r.move(1200, 640, frames=1); r.hold(20)
ITEMS = dict(Sparks=555, Embers=577, Ash=599, Debris=621)
for name in ("Sparks", "Embers", "Ash", "Debris"):
    r.move(1750, 509, frames=10); r.click(); r.hold(5)
    r.move(1665, ITEMS[name], frames=6); r.click(); r.hold(4)
    r.move(1250, 640, frames=12); r.hold(54)
r.save(end_hold=0.5)
