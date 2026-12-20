"""tf_dye.mp4: three dyed spheres turning around Pivot, slow at first, then 2x the old speed (old: 2 turns in 72 frames). 5 s, 24 fps"""
import os, sys, time, math
sys.path.insert(0, os.path.expanduser("~/.agents/skills/blender-headless/scripts"))
from agent_exec import send
PORT = int(os.environ["BL_AGENT_PORT"])
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
W0 = 4 * math.pi / 72                      # the old speed, radians per frame
PRE, N = 48, 120
SETUP = '''
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
for b, c in zip(("Ball0", "Ball1", "Ball2"), [(1.0, 0.04, 0.02), (0.03, 0.18, 1.0), (1.0, 0.78, 0.0)]):
    bpy.data.objects[b].sloppy_fire_dye_color = c
L = bpy.data.objects["Light"]; L.location = (5.47 * 1.15, 0.4 * 1.15, 5.31 * 1.15)
live._PLAYING.clear()
dom = bpy.data.objects["Ball0_LiveFire"]
live.SIMS[dom.name] = live.new_sim(dom, s)
'''
STEP = '''
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
s = bpy.context.scene.sloppy_fire
bpy.data.objects["Pivot"].rotation_euler.z = %f
bpy.context.view_layer.update()
sim = live.SIMS["Ball0_LiveFire"]
for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''
SHOT = '''import bpy
_w = bpy.context.window_manager.windows[0]
with bpy.context.temp_override(window=_w, screen=_w.screen):
    bpy.ops.screen.screenshot(filepath=%r)
'''
send("execute_code", {"code": SETUP}, port=PORT)
ang = 0.0
for i in range(PRE):                        # warm-up at the slow speed: the plumes are there at the first frame
    ang += 0.25 * W0
    send("execute_code", {"code": STEP % ang}, port=PORT)
for i in range(N):
    t = i / (N - 1)
    e = t * t * (3 - 2 * t)                 # ease in and out
    ang += W0 * (0.25 + (2.0 - 0.25) * e)
    send("execute_code", {"code": STEP % ang}, port=PORT)
    time.sleep(0.12)
    p = os.path.join(OUT, "f%04d.png" % i)
    send("execute_code", {"code": SHOT % p}, port=PORT)
    for _ in range(200):
        if os.path.exists(p) and os.path.getsize(p) > 0: break
        time.sleep(0.02)
print("done", OUT)
