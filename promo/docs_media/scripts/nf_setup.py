import bpy, bmesh, sys, math
from mathutils import Vector
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
sc = bpy.context.scene; s = sc.sloppy_fire
s.live_show_status = False
s.live_fuel = FUEL
cube = bpy.data.objects["Cube"]
if cube.data.name != "Suzanne":
    me = bpy.data.meshes.new("Suzanne"); bm = bmesh.new()
    bmesh.ops.create_monkey(bm); bmesh.ops.scale(bm, vec=(1.3, 1.3, 1.3), verts=bm.verts)
    bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    cube.data = me
    m = cube.modifiers.new("Subdiv", "SUBSURF"); m.levels = 1
cube.location = (0, 0, 0.4); cube.rotation_euler = (0, 0, 0)
live._PLAYING.clear()
dom = bpy.data.objects["Cube_LiveFire"]
sim = live.new_sim(dom, s)
for i in range(120):
    for _ in range(s.live_substeps): sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)
win = bpy.context.window
area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = area.spaces.active; r = sp.region_3d
r.view_perspective = "PERSP"
from mathutils import Euler
r.view_rotation = Euler((math.radians(RX), 0, math.radians(RZ))).to_quaternion()
r.view_location = (DX, 0, VZ); r.view_distance = DIST
for o in bpy.context.selected_objects: o.select_set(False)
sp.overlay.show_cursor = False
print("NS ok", sim.N)
