"""Chapter: Geometry Nodes - the docs sample file (opened without its UI: the maximised viewport and the sidebar stay)"""
from common import rec, L
T = L["ch8"]
ES = "/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt/es_run.blend"
r = rec("ch8")
r.run(f'import bpy\nbpy.ops.wm.open_mainfile(filepath={ES!r}, load_ui=False)')
import time; time.sleep(3)   # noqa: E401,E702
r.bl('''
for win in bpy.context.window_manager.windows:
    if win.screen.is_animation_playing:
        with bpy.context.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.animation_cancel(restore_frame=False)
live._PLAYING.clear()
dom = doms()[0]
sim = live.new_sim(dom, s); live.SIMS[dom.name] = sim; live._PLAYING.add(dom.name); live._ensure_draw_handler()
sc.frame_set(1); live._TL_DRIVE.update(on=True, frame=1)
sp.overlay.show_text = False; sp.overlay.show_stats = False
sp.shading.background_type = "VIEWPORT"; sp.shading.background_color = (0.035, 0.035, 0.04)
sp.show_region_ui = True
select("Burst Emitter"); s.live_show_status = False
''')
r.frame_box(frames=1, rx=76, rz=30, dm=1.05, lift=-0.6)
r.move(1180, 640, frames=1); r.hold(8)
r.say(T[0])
r.hold(10)
r.say(T[2])
r.move(1300, 620, frames=40)
r.say(T[3])
r.hold(30)
r.mode = "none"
r.bl('area.ui_type = "GeometryNodeTree"')
r.hold(3)
r.run('''import bpy
w = bpy.context.window_manager.windows[0]
area = max(w.screen.areas, key=lambda a: a.width * a.height)
for rg in area.regions:
    if rg.type == "WINDOW":
        with bpy.context.temp_override(window=w, area=area, region=rg):
            bpy.ops.node.view_all()
''')
r.say(T[1])
r.move(700, 500, frames=30); r.hold(10); r.move(1200, 520, frames=30)
r.wait_speech(0.3)
r.hold(20)
r.run('import bpy\nw = bpy.context.window_manager.windows[0]\nmax(w.screen.areas, key=lambda a: a.width * a.height).ui_type = "VIEW_3D"')
r.save(end_hold=0.2)
