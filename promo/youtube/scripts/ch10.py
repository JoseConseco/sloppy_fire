"""Chapter: outro - a fire with the sidebar closed, the last two lines"""
from common import rec, L
T = L["ch10"]
r = rec("ch10")
r.bl('reset(); bpy.data.objects["Cube"].hide_set(True); start("FIRE", "FIRE_WALL", n=80); select(); sp.show_region_ui = False; sp.overlay.show_cursor = False')
r.frame_box(frames=1, rx=80, rz=24, dm=0.9, shift=0.0)
r.move(1918, 1031, frames=1)
r.say(T[0])
r.spin(max(10, r.speech_end - r.n + 6))
r.say(T[1])
r.spin(max(60, r.speech_end - r.n + 40))
r.bl('sp.overlay.show_cursor = True')
r.save(end_hold=0.6)
