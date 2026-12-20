"""Record N frames, one simulation step each (or, with --baked, frames F0..F1 of the baked playback, REPEAT times): screenshots f%04d.png"""
import os, sys, time
sys.path.insert(0, os.path.expanduser("~/.agents/skills/blender-headless/scripts"))
from agent_exec import send
PORT = int(os.environ["BL_AGENT_PORT"])
out, n = sys.argv[1], int(sys.argv[2])
baked = len(sys.argv) > 3 and sys.argv[3] == "--baked"
os.makedirs(out, exist_ok=True)
STEP = '''
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
s = bpy.context.scene.sloppy_fire
for sim in live.SIMS.values():
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''
FRAME = '''
import bpy
sc = bpy.context.scene
sc.frame_set(sc.frame_start + (%d %% (sc.frame_end - sc.frame_start + 1)))
for a in bpy.context.window.screen.areas: a.tag_redraw()
'''
SHOT = '''import bpy
_w = bpy.context.window_manager.windows[0]
with bpy.context.temp_override(window=_w, screen=_w.screen):
    bpy.ops.screen.screenshot(filepath=%r)
'''
for i in range(n):
    send("execute_code", {"code": FRAME % i if baked else STEP}, port=PORT)
    time.sleep(0.15)
    p = os.path.join(out, "f%04d.png" % i)
    send("execute_code", {"code": SHOT % p}, port=PORT)
    for _ in range(150):
        if os.path.exists(p) and os.path.getsize(p) > 0: break
        time.sleep(0.02)
print("done", out, n)
