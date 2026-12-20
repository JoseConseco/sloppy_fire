"""Live GPU docs video, scene setup (nested session, add-on enabled; run rec_live_setup_view.py in a SEPARATE call after it):
a log pile at the origin, frames 1-48, Live GPU defaults (Fire / Campfire, Mid), sidebar on the Sloppy Fire tab, 3/4 view."""

import math
import sys

import bpy
from mathutils import Euler

import agent_lib as agent

sc = bpy.context.scene
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
live._PLAYING.clear()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
for d in (bpy.data.meshes, bpy.data.volumes, bpy.data.materials, bpy.data.node_groups):
    for x in list(d):
        if x.users == 0:
            d.remove(x)
logs = []
for k in range(4):  # a small teepee of logs
    a = k * math.pi / 2 + 0.4
    with agent.ctx():
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.09, depth=1.3,
                                            location=(math.cos(a) * 0.28, math.sin(a) * 0.28, 0.42),
                                            rotation=(0, math.radians(58), a + math.pi))
    logs.append(bpy.context.active_object)
with agent.ctx():
    for o in bpy.data.objects:
        o.select_set(o in logs)
    bpy.context.view_layer.objects.active = logs[0]
    bpy.ops.object.join()
    bpy.ops.object.shade_smooth()
logs = bpy.context.active_object
logs.name = "Logs"
mat = bpy.data.materials.new("Wood")
mat.diffuse_color = (0.18, 0.1, 0.05, 1.0)
logs.data.materials.append(mat)
sc.frame_start, sc.frame_end = 1, 48
sc.frame_set(1)
s = sc.sloppy_fire
s.live_preset_category = "FIRE"
live.apply_preset(s, "CAMPFIRE")
s.live_quality = "MID"
p = bpy.context.preferences
p.inputs.use_mouse_continuous = False
p.view.show_tooltips_python = False
p.view.smooth_view = 0
view3d = next(a for a in bpy.context.window.screen.areas if a.type == "VIEW_3D")
sp = view3d.spaces.active
sp.overlay.show_stats = False
sp.shading.type = "SOLID"
sc.cursor.location = (0, 0, 0)
tl = next((a for a in bpy.context.window.screen.areas if a.type == "DOPESHEET_EDITOR"), None)
if tl:
    with bpy.context.temp_override(area=tl, region=next(r for r in tl.regions if r.type == "WINDOW")):
        bpy.ops.action.view_all()
agent.sidebar(True, tab="Sloppy Fire")
rv = sp.region_3d
rv.view_perspective = "PERSP"
rv.view_rotation = Euler((math.radians(78), 0, math.radians(18))).to_quaternion()
rv.view_location = (0.2, 0, 1.6)
rv.view_distance = 7.5
logs.select_set(False)
bpy.context.view_layer.objects.active = None
print("setup done")
