"""Chapter: Particles (needs: Particles open, the other panels closed; the Campfire starts with Embers)"""
from common import rec, L, CAMPFIRE
T = L["ch7"]
KIND = dict(SPARKS=555, EMBERS=576, ASH=598, DEBRIS=621)


def kind(k):
    r.move(1783, 510, frames=12); r.hold(2); r.click(); r.hold(8)
    r.move(1730, KIND[k], frames=10); r.hold(3); r.click(); r.hold(4)
    r.move(1180, 600, frames=14)


r = rec("ch7")
r.bl(CAMPFIRE)
r.move(1180, 640, frames=1); r.hold(8)
r.say(T[0])
kind("SPARKS"); r.hold(40)
r.say(T[1])
r.hold(20); kind("EMBERS"); r.hold(40)
r.say(T[2])
kind("ASH"); r.hold(50); kind("DEBRIS"); r.hold(50)
r.say(T[3])
kind("SPARKS")
r.move(1783, 686, frames=14); r.hold(14); r.move(1783, 774, frames=10); r.hold(14); r.move(1783, 1016, frames=10); r.hold(14)
r.say(T[4])
r.move(1180, 640, frames=20); r.hold(40)
r.save(end_hold=0.5)
