"""Chapter: bake and render (needs: all sub-panels closed). Bakes 72 frames of the Campfire with a real click, plays the bake with the
timeline, shows one frame in Cycles' rendered view, then Advanced (Custom Range, Seamless Loop) and Sprite Export"""
import shutil
import time
from common import rec, L, CAMPFIRE
T = L["ch9"]
CACHE = "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt/sloppy_fire_cache"
ADV_Y, SPR_Y = 505, 530            # headers after the bake, all sub-panels closed
RANGE_Y, LOOP_Y = 689, 755         # Custom Range and Seamless Loop with Advanced open
RENDER = ('sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.preview_samples = 64; '
          'sc.view_settings.view_transform = "Standard"; '
          'next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND").inputs[1].default_value = 0.2')
UNRENDER = ('sc.render.engine = "BLENDER_EEVEE"; sc.view_settings.view_transform = "AgX"; '
            'next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND").inputs[1].default_value = 1.0; '
            'bpy.data.objects["Cube"].hide_set(False)')
shutil.rmtree(CACHE, ignore_errors=True)
r = rec("ch9")
r.bl(UNRENDER + '; ' + CAMPFIRE + '; sc.frame_end = 72; s.live_show_bake = True')
r.move(1180, 640, frames=1); r.hold(8)
r.say(T[0])
r.hold(20)
r.say(T[1])
r.move(1718, 349, frames=20); r.hold(4)
r.mode = "none"                    # the bake moves the timeline itself
r.click()
t0 = time.time()
while time.time() - t0 < 300:
    r.hold(3)
    if "DONE" in str(r.bl('print("DONE" if live._baked_volumes(sc) else "")')):
        break
r.move(1180, 640, frames=12)
r.say(T[2])
r.bl('sc.frame_set(1)')
r.mode = "frames"                  # the bake plays with the timeline
r.hold(30)
r.say(T[3])
r.hold(20)
r.mode = "none"
r.bl('sc.frame_set(60)')
r.move(1845, 37, frames=20); r.hold(2); r.click()
r.bl(RENDER + '; bpy.data.objects["Cube"].hide_set(True)')
r.move(1180, 640, frames=16); r.hold(70)
r.move(1806, 37, frames=20); r.hold(2); r.click()
r.bl(UNRENDER + '; sp.shading.type = "SOLID"')
r.mode = "frames"
r.hold(6)
r.say(T[4])
r.move(1610, ADV_Y, frames=20); r.hold(2); r.click(); r.hold(6)
r.move(1650, RANGE_Y, frames=14); r.hold(16)
r.move(1650, LOOP_Y, frames=12); r.hold(30)
r.move(1610, ADV_Y, frames=14); r.hold(2); r.click(); r.hold(4)
r.say(T[5])
r.move(1610, SPR_Y, frames=16); r.hold(2); r.click(); r.hold(8)
r.move(1180, 640, frames=16); r.hold(40)
r.move(1610, SPR_Y, frames=16); r.click(); r.hold(10)
r.save(end_hold=0.5)
