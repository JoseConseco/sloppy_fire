"""Docs recording scene, step 1 of 2 (nested session, add-on enabled): Suzanne at the origin, settings, 3/4 view framed on it.
Then run rec_setup_view.py in a SEPARATE call (the view must redraw in between)."""


import bpy

import agent_lib as agent

sc = bpy.context.scene
view3d = next(a for a in bpy.context.window.screen.areas if a.type == "VIEW_3D")
sp = view3d.spaces.active
rv = sp.region_3d
m = bpy.data.objects.get("Suzanne")

for o in list(bpy.data.objects):
    if o.type == "MESH":
        bpy.data.objects.remove(o)
bpy.ops.mesh.primitive_monkey_add(size=1.0, location=(0, 0, 0))
m = bpy.context.active_object
m.name = "Suzanne"
bpy.ops.object.shade_smooth()
sc.frame_start, sc.frame_end = 1, 80
sc.frame_set(1)
sc.turbo_fire.resolution = 40
sc.turbo_fire.height = 4.0
tl = next((a for a in bpy.context.window.screen.areas if a.type == "DOPESHEET_EDITOR"), None)
if tl:  # fit the timeline ruler to the frame range
    with bpy.context.temp_override(area=tl, region=next(r for r in tl.regions if r.type == "WINDOW")):
        bpy.ops.action.view_all()
bpy.context.preferences.inputs.use_mouse_continuous = False
sp.overlay.show_stats = False
sc.cursor.location = (0, 0, 0)
agent.sidebar(True, tab="Item")  # set the tab while Suzanne is active (the Item tab exists only then); step 2 closes it
import math
from mathutils import Euler
rv.view_perspective = "PERSP"
rv.view_rotation = Euler((math.radians(72), 0, math.radians(20))).to_quaternion()
with agent.ctx():
    bpy.ops.view3d.view_selected()
print("step 1 done")
