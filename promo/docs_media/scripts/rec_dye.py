import os, sys, time, math
sys.path.insert(0, os.path.expanduser("~/.agents/skills/blender-headless/scripts"))
from agent_exec import send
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
for i in range(84):
    send("execute_code", {"code": STEP % (4 * math.pi * i / 72)}, port=9881)
    time.sleep(0.12)
    p = "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/docs/dyef/f%04d.png" % i
    send("execute_code", {"code": SHOT % p}, port=9881)
    for _ in range(100):
        if os.path.exists(p) and os.path.getsize(p) > 0: break
        time.sleep(0.02)
print("done")
