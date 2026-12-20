"""YouTube intro video: shared recorder. Every recorded frame first moves the scene one frame on, with Sloppy Fire's
'timeline drives the fire' flag held on, so playing fires step once per video frame (paused ones stay as they are) and
the fire never freezes while a line is spoken."""
import os
import re
import sys
import tempfile

TMP = os.path.expanduser("~/.cache/tf_yt_tmp")      # frames on disk, not in the RAM-backed /tmp
os.makedirs(TMP, exist_ok=True)
tempfile.tempdir = TMP
sys.path.insert(0, os.path.expanduser("~/.agents/skills/blender-voiceover-video/scripts"))
from voiceover import VoiceRecorder, send, speak   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CROP = (0, 26, 1920, 1032)

STEP = '''
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene
live._TL_DRIVE.update(on=True, frame=sc.frame_current)
if live._PLAYING:
    sc.frame_set(sc.frame_current + 1)
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''

PRE = '''
import bpy, sys, math
from mathutils import Euler, Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
w = bpy.context.window_manager.windows[0]
area = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r3 = sp.region_3d
def view(rx, rz, loc, dist):
    r3.view_perspective = "PERSP"; r3.view_rotation = Euler((math.radians(rx), 0, math.radians(rz))).to_quaternion()
    r3.view_location = Vector(loc); r3.view_distance = dist
def doms():
    return [o for o in sc.objects if o.get(live.LIVE_TAG)]
def select(*names):
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = None
    for n in names:
        o = bpy.data.objects[n]; o.select_set(True); bpy.context.view_layer.objects.active = o
def reset(keep=("Cube", "Light", "Camera")):
    live._PLAYING.clear()
    for d in doms():
        select(d.name)
        with bpy.context.temp_override(window=w, area=area):
            bpy.ops.sloppy_fire.live_remove()
    for o in list(sc.objects):
        if o.name not in keep: bpy.data.objects.remove(o)
    select()
    c = bpy.data.objects.get("Cube")
    if c: c.location = (0, 0, 0.5); c.scale = (0.5, 0.5, 0.5); c.rotation_euler = (0, 0, 0); c.hide_set(False)
    s.live_show_status = False; s.live_timeline_play = False
    sc.frame_start, sc.frame_end = 1, 250; sc.frame_set(1)
    live._TL_DRIVE.update(on=True, frame=1)
    sc.cursor.location = (0, 0, 0)
    sp.overlay.show_text = False; sp.overlay.show_stats = False
    sp.shading.type = "SOLID"; sp.shading.background_type = "VIEWPORT"; sp.shading.background_color = (0.035, 0.035, 0.04)
    bpy.context.preferences.view.show_tooltips_python = False
    bpy.context.preferences.inputs.use_mouse_continuous = False
def warm(n):
    for d in doms():
        sim = live.SIMS.get(d.name)
        for _ in range(n):
            for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
def start(cat, key, sel=(), n=0):
    s.live_preset_category = cat; s.live_preset = key
    select(*sel)
    with bpy.context.temp_override(window=w, area=area):
        bpy.ops.sloppy_fire.live_start()
    live._TL_DRIVE.update(on=True, frame=sc.frame_current)
    warm(n)
'''


FRAMES = '''
import bpy
sc = bpy.context.scene
f = sc.frame_current + 1
sc.frame_set(f if f <= sc.frame_end else sc.frame_start)
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''


class Burning(VoiceRecorder):
    mode = "live"          # live: step the playing fires; frames: play the frame range in a loop (a bake); none: leave Blender alone

    def frame(self):
        if self.mode != "none":
            send('execute_code', {'code': STEP if self.mode == "live" else FRAMES}, port=self.port)
        super().frame()

    def still(self, frames):           # never re-paint an old picture: the fire moves while a line is spoken
        return self.hold(frames)

    def bl(self, code):
        """Python in Blender with the PRE helpers; returns what it printed"""
        return self.run(PRE + code)

    def slide(self, prop, a, b, frames=16, fmt="{:.2f}", owner="s"):
        """Change a setting smoothly over `frames` (the panel shows it change; the pointer should be on its field)"""
        for k in range(1, frames + 1):
            t = k / frames
            t = t * t * (3 - 2 * t)
            v = a + (b - a) * t
            send('execute_code', {'code': PRE + f"{owner}.{prop} = {v!r}"}, port=self.port)
            self.frame()


    def frame_box(self, frames=20, rx=78, rz=34, dm=1.25, lift=0.0, shift=0.14, which=0):
        """Ease the view onto the fire box (the box sits in the middle of the area left of the sidebar)"""
        vals = self.bl(f"""
d = doms()[{which}]
bb = [d.matrix_world @ Vector(c) for c in d.bound_box]
lo = Vector([min(c[i] for c in bb) for i in range(3)]); hi = Vector([max(c[i] for c in bb) for i in range(3)])
q1 = Euler((math.radians({rx}), 0, math.radians({rz}))).to_quaternion()
d1 = (hi - lo).length * {dm}
l1 = (lo + hi) / 2 + Vector((0, 0, {lift})) + (q1 @ Vector((1, 0, 0))) * d1 * {shift}
q0 = r3.view_rotation; l0 = r3.view_location
print("FB", *q0, *l0, r3.view_distance, *q1, *l1, d1)
""").split("FB")[1].split()
        v = [float(x) for x in vals]
        q0, l0, d0, q1, l1, d1 = v[0:4], v[4:7], v[7], v[8:12], v[12:15], v[15]
        for k in range(1, max(frames, 1) + 1):
            t = k / max(frames, 1)
            t = t * t * (3 - 2 * t)
            code = PRE + (f"from mathutils import Quaternion\n"
                          f"r3.view_rotation = Quaternion({q0}).slerp(Quaternion({q1}), {t})\n"
                          f"r3.view_location = Vector({l0}).lerp(Vector({l1}), {t})\n"
                          f"r3.view_distance = {d0 + (d1 - d0) * t}")
            send('execute_code', {'code': code}, port=self.port)
            self.frame()

    def spin(self, frames, deg_per_frame=0.25):
        """Orbit the view slowly around its centre, one small turn per recorded frame"""
        code = PRE + ("from mathutils import Quaternion\n"
                      f"r3.view_rotation = Quaternion((0, 0, 1), math.radians({deg_per_frame})) @ r3.view_rotation")
        for _ in range(frames):
            send('execute_code', {'code': code}, port=self.port)
            self.frame()

def rec(name, **kw):
    return Burning(os.path.join(HERE, "out", name + ".mp4"), crop=CROP, model='qwen3_tts', **kw)


def pregen(path):
    """Generate (cache) every r.say("...") line of a take script before recording; prints the lengths"""
    total = 0.0
    for t in re.findall(r'r\.say\("((?:[^"\\]|\\.)*)"', open(path).read()):
        _, sec = speak(t, 'bartosz', 'qwen3_tts')
        total += sec
        print(f"{sec:5.2f}  {t}")
    print(f"speech {total:.1f} s")


if __name__ == "__main__":
    pregen(sys.argv[1])
