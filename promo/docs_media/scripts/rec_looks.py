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
r.move(1200, 640, frames=1); r.hold(24)
B = dict(Default=(1505, 458), Night=(1610, 458), Inferno=(1717, 458), Soft=(1823, 458),
         Daylight=(1505, 480), Cinematic=(1610, 480), Toon=(1717, 480), Blast=(1823, 480))
for name in ("Night", "Soft", "Daylight", "Cinematic", "Toon", "Blast", "Default"):
    r.move(*B[name], frames=8); r.click(); r.hold(22)
r.move(1750, 527, frames=10); r.click(); r.hold(8)            # Flame Color swatch
r.move(1705, 428, frames=10); r.down(); r.move(1794, 428, frames=26); r.up(); r.hold(10)   # Hue
r.move(1520, 700, frames=12); r.click(); r.hold(10)           # click outside: close the picker
r.move(1700, 572, frames=10); r.down(); r.move(1745, 572, frames=24); r.up(); r.hold(8)    # Brightness 0.9 -> ~1.8
r.move(1250, 700, frames=14); r.hold(30)
r.save(end_hold=0.5)
