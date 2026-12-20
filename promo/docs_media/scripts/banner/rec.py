import os, sys, time
sys.path.insert(0, os.path.expanduser("~/.agents/skills/blender-headless/scripts"))
from agent_exec import send
OUT = os.path.expanduser("~/.cache/tf_banner")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 156
STEP = '''
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
s = bpy.context.scene.sloppy_fire
sim = live.SIMS["Cube_LiveFire"]
for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''
SHOT = '''import bpy
_w = bpy.context.window_manager.windows[0]
with bpy.context.temp_override(window=_w, screen=_w.screen):
    bpy.ops.screen.screenshot(filepath=%r)
'''
port = int(os.environ["BL_AGENT_PORT"])
for i in range(N):
    send("execute_code", {"code": STEP}, port=port)
    time.sleep(0.12)
    p = os.path.join(OUT, "f%04d.png" % i)
    send("execute_code", {"code": SHOT % p}, port=port)
    for _ in range(200):
        if os.path.exists(p) and os.path.getsize(p) > 0: break
        time.sleep(0.02)
print("done", N)
