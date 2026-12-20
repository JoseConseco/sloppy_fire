"""tf_lights.mp4: Smoke Plume with a blue and an orange point lamp (60 W, 1.3 m out) turning once around it in 72 frames.
Every frame is taken twice: Scene Lights off | on (the same simulation step). 84 frames: the last 12 are cross-faded into the first"""
import os, sys, time, math
sys.path.insert(0, os.path.expanduser("~/.agents/skills/blender-headless/scripts"))
from agent_exec import send
PORT = int(os.environ["BL_AGENT_PORT"])
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
SETUP = '''
import bpy
bpy.data.objects["Blue Lamp"].data.color = (0.3, 0.5, 1.0)
'''
STEP = '''
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
s = bpy.context.scene.sloppy_fire
bpy.data.objects["LampPivot"].rotation_euler.z = %f
bpy.context.view_layer.update()
sim = live.SIMS["Cube_LiveFire"]
for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
s.live_scene_lights = %s
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''
TOGGLE = '''
import bpy
bpy.context.scene.sloppy_fire.live_scene_lights = %s
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''
SHOT = '''import bpy
_w = bpy.context.window_manager.windows[0]
with bpy.context.temp_override(window=_w, screen=_w.screen):
    bpy.ops.screen.screenshot(filepath=%r)
'''


def shot(p):
    time.sleep(0.12)
    send("execute_code", {"code": SHOT % p}, port=PORT)
    for _ in range(200):
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return
        time.sleep(0.02)


send("execute_code", {"code": SETUP}, port=PORT)
for i in range(84):
    send("execute_code", {"code": STEP % (2 * math.pi * i / 72, "False")}, port=PORT)
    shot(os.path.join(OUT, "off_%04d.png" % i))
    send("execute_code", {"code": TOGGLE % "True"}, port=PORT)
    shot(os.path.join(OUT, "on_%04d.png" % i))
print("done", OUT)
