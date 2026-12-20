"""Exploding emitter: a Geometry Nodes simulation zone blows a sphere apart, each piece carries tf_fuel / tf_velocity"""
import bpy, sys
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
for ng in list(bpy.data.node_groups):
    if ng.name.startswith("TF "): bpy.data.node_groups.remove(ng)
sc = bpy.context.scene; sc.frame_start, sc.frame_end = 1, 250; sc.frame_set(1)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.5, location=(0, 0, 0.6))
em = bpy.context.active_object; em.name = "Burst Emitter"

ng = bpy.data.node_groups.new("TF Exploding Emitter", "GeometryNodeTree")
ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
for name, dflt in (("Delay (s)", 0.6), ("Speed", 2.5), ("Speed Up", 3.5), ("Gravity", 1.0), ("Burn Time (s)", 2.5)):
    ng.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat").default_value = dflt
N, L = ng.nodes, ng.links
def node(t, x, y, label=None, **inp):
    n = N.new(t); n.location = (x, y)
    if label: n.label = label
    for k, v in inp.items(): n.inputs[k].default_value = v
    return n
def math(op, x, y, a=None, b=None, label=None):
    n = node("ShaderNodeMath", x, y, label); n.operation = op
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: L.new(v, n.inputs[i])
    return n.outputs[0]
def vmath(op, x, y, a=None, b=None, scale=None, label=None):
    n = node("ShaderNodeVectorMath", x, y, label); n.operation = op
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, tuple): n.inputs[i].default_value = v
        else: L.new(v, n.inputs[i])
    if scale is not None:
        if isinstance(scale, (int, float)): n.inputs["Scale"].default_value = scale
        else: L.new(scale, n.inputs["Scale"])
    return n.outputs["Vector"]
gin = node("NodeGroupInput", -1800, 0); gout = node("NodeGroupOutput", 1900, 0)
# pieces: every face on its own, with a start velocity out from the centre (+ up, + a random kick per piece)
split = node("GeometryNodeSplitEdges", -1500, 100); L.new(gin.outputs["Geometry"], split.inputs["Mesh"])
fc = node("GeometryNodeFieldOnDomain", -1500, -150, "face centre"); fc.domain = "FACE"; fc.data_type = "FLOAT_VECTOR"
L.new(node("GeometryNodeInputPosition", -1700, -150).outputs[0], fc.inputs[0])
fid = node("GeometryNodeFieldOnDomain", -1500, -350, "face id"); fid.domain = "FACE"; fid.data_type = "INT"
L.new(node("GeometryNodeInputIndex", -1700, -350).outputs[0], fid.inputs[0])
rnd = node("FunctionNodeRandomValue", -1300, -350, "kick"); rnd.data_type = "FLOAT_VECTOR"
rnd.inputs["Min"].default_value = (-1.5, -1.5, -0.5); rnd.inputs["Max"].default_value = (1.5, 1.5, 2.0); L.new(fid.outputs[0], rnd.inputs["ID"])
cen = vmath("SUBTRACT", -1300, -150, fc.outputs[0], (0.0, 0.0, 0.0), label="from the centre")
out = vmath("SCALE", -1100, -150, vmath("NORMALIZE", -1200, -50, cen), scale=gin.outputs["Speed"])
upv = node("ShaderNodeCombineXYZ", -1100, -300); L.new(gin.outputs["Speed Up"], upv.inputs[2])
v0 = vmath("ADD", -900, -200, vmath("ADD", -1000, -200, out, upv.outputs[0]), rnd.outputs["Value"], label="start velocity")
st0 = node("GeometryNodeStoreNamedAttribute", -800, 100, "vel"); st0.data_type = "FLOAT_VECTOR"; st0.inputs["Name"].default_value = "vel"
L.new(split.outputs[0], st0.inputs["Geometry"]); L.new(v0, st0.inputs["Value"])
# simulation zone: age; after the delay the pieces fly (gravity, a little air drag) and stop on the floor
si = node("GeometryNodeSimulationInput", -550, 100); so = node("GeometryNodeSimulationOutput", 900, 100); si.pair_with_output(so)
so.state_items.new("FLOAT", "Age")
L.new(st0.outputs[0], si.inputs["Geometry"])
dt = si.outputs["Delta Time"]
age = math("ADD", -350, -250, si.outputs["Age"], dt, label="age")
L.new(age, so.inputs["Age"])
moving = math("GREATER_THAN", -350, -400, age, None, label="exploded?"); L.new(gin.outputs["Delay (s)"], moving.node.inputs[1])
dtm = math("MULTIPLY", -150, -400, dt, moving, label="dt while flying")
nv = node("GeometryNodeInputNamedAttribute", -350, -50); nv.data_type = "FLOAT_VECTOR"; nv.inputs["Name"].default_value = "vel"
g = math("MULTIPLY", -150, -550, gin.outputs["Gravity"], -9.81)
gz = node("ShaderNodeCombineXYZ", 0, -550); L.new(math("MULTIPLY", -50, -650, g, dtm), gz.inputs[2])
drag = math("SUBTRACT", 0, -250, 1.0, math("MULTIPLY", -150, -250, dtm, 0.6), label="air drag")
vnew = vmath("ADD", 200, -150, vmath("SCALE", 100, -50, nv.outputs["Attribute"], scale=drag), gz.outputs[0], label="new velocity")
pos = node("GeometryNodeInputPosition", 200, -350)
pnew = vmath("ADD", 400, -300, pos.outputs[0], vmath("SCALE", 300, -400, vnew, scale=dtm))
sxyz = node("ShaderNodeSeparateXYZ", 500, -450); L.new(pnew, sxyz.inputs[0])
cxyz = node("ShaderNodeCombineXYZ", 650, -450, "on the floor"); L.new(sxyz.outputs[0], cxyz.inputs[0]); L.new(sxyz.outputs[1], cxyz.inputs[1])
L.new(math("MAXIMUM", 600, -600, sxyz.outputs[2], 0.02), cxyz.inputs[2])
stv = node("GeometryNodeStoreNamedAttribute", 450, 100, "vel"); stv.data_type = "FLOAT_VECTOR"; stv.inputs["Name"].default_value = "vel"
L.new(si.outputs["Geometry"], stv.inputs["Geometry"]); L.new(vnew, stv.inputs["Value"])
sp = node("GeometryNodeSetPosition", 700, 100); L.new(stv.outputs[0], sp.inputs["Geometry"]); L.new(cxyz.outputs[0], sp.inputs["Position"])
L.new(sp.outputs[0], so.inputs["Geometry"])
# Sloppy Fire attributes from the simulation: fuel burns out after the blast, gas leaves at the piece's speed, sparks at the blast
since = math("SUBTRACT", 1050, -250, so.outputs["Age"], gin.outputs["Delay (s)"], label="time since the blast")
left = math("DIVIDE", 1200, -250, since, gin.outputs["Burn Time (s)"])
fuel = math("MULTIPLY", 1350, -250, math("SUBTRACT", 1300, -350, 1.0, left), 1.5, label="fuel"); fuel.node.use_clamp = False
fuelc = math("MAXIMUM", 1450, -250, fuel, 0.0)
burst = math("MULTIPLY", 1350, -450, math("MULTIPLY", 1250, -450, math("GREATER_THAN", 1150, -450, since, 0.0), math("LESS_THAN", 1150, -550, since, 0.2)), 60.0, label="spark burst")
nv2 = node("GeometryNodeInputNamedAttribute", 1150, -700); nv2.data_type = "FLOAT_VECTOR"; nv2.inputs["Name"].default_value = "vel"
geo = so.outputs["Geometry"]
for i, (nm, dtp, src) in enumerate((("tf_fuel", "FLOAT", fuelc), ("tf_velocity", "FLOAT_VECTOR", nv2.outputs["Attribute"]), ("tf_particles", "FLOAT", burst))):
    st = node("GeometryNodeStoreNamedAttribute", 1100 + i * 250, 100, nm); st.data_type = dtp; st.inputs["Name"].default_value = nm
    L.new(geo, st.inputs["Geometry"]); L.new(src, st.inputs["Value"]); geo = st.outputs["Geometry"]
L.new(geo, gout.inputs[0])
em.modifiers.new("Exploding Emitter", "NODES").node_group = ng

s = sc.sloppy_fire
bpy.ops.sloppy_fire.live_start(); live._PLAYING.clear()
s.live_preset_category = "FIRE"; s.live_preset = "BONFIRE"; live._PLAYING.clear()
s.live_play_timeline = True
s.live_particles = "SPARKS"; s.live_particle_rate = 60.0; s.live_particle_size = 0.004; s.live_particle_speed = 6.0
dom = next(o for o in bpy.data.objects if o.get(live.LIVE_TAG))
bx, by, bz = 8.0, 8.0, 5.0                       # a box by hand: the pieces fly ~3 m
me = dom.data
for v in me.vertices:
    v.co = (bx / 2 * (1 if v.co.x > 0 else -1), by / 2 * (1 if v.co.y > 0 else -1), bz / 2 * (1 if v.co.z > 0 else -1))
me.update(); dom.scale = (1, 1, 1); dom.location = (0, 0, bz / 2 - 0.05)
dom[live.LIVE_TAG + "_manual_box"] = True
bpy.context.view_layer.update()
bpy.ops.sloppy_fire.live_reset()
ev = em.evaluated_get(bpy.context.evaluated_depsgraph_get())
print("BD", em.name, "faces", len(ev.data.polygons), "attrs", sorted(a.name for a in ev.data.attributes if a.name.startswith("tf_")), "box", tuple(dom.dimensions), "frame", sc.frame_current)
