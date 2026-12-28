"""Ready-made emitter shapes: small Geometry Nodes groups that move by themselves (burning patches, a shell with holes, a shape that
morphs, a spiral). Each ends in the 'Sloppy Fire Emitter' group or is a plain mesh, so the live fire reads it like any other emitter.
The groups are ordinary nodes: change them, or copy them into your own trees."""
import math

import bpy

from . import live

VERSION = 1      # a group made by an older version of this file is left alone; the new one gets its own name


def _set(it, kw):
    for k, v in kw.items():
        setattr(it, k, v)


class _Tree:
    """A Geometry Nodes group being made: short helpers to add nodes and link them"""

    def __init__(self, name, desc, inputs):
        self.ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
        self.ng.description = desc
        self.ng.is_modifier = True
        self.ng["sloppy_fire_shape"] = VERSION
        io = self.ng.interface
        io.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        io.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        for nm, typ, dflt, lo, hi, tip in inputs:
            it = io.new_socket(nm, in_out="INPUT", socket_type="NodeSocket" + typ)
            it.default_value, it.min_value, it.max_value, it.description = dflt, lo, hi, tip
            if nm in ("Size", "Radius", "Height", "Thickness", "Patch Size", "Hole Size"):
                it.subtype = "DISTANCE"
        self.x = 0
        self.inp = self.node("NodeGroupInput")
        self.out = self.node("NodeGroupOutput")

    def node(self, idname, **kw):
        n = self.ng.nodes.new(idname)
        n.location = (self.x, 0 if len(self.ng.nodes) % 2 else -260)
        self.x += 170
        _set(n, kw)
        return n

    def link(self, a, b):
        self.ng.links.new(a, b)

    def put(self, sock, v):
        """v: a socket (linked) or a value"""
        if isinstance(v, bpy.types.NodeSocket):
            self.link(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.put(n.inputs[i], v)
        return n.outputs[0]

    def vec(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs["Scale"], scale)
        return n.outputs["Value" if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else "Vector"]

    def time(self):
        return self.node("GeometryNodeInputSceneTime").outputs["Seconds"]

    def noise(self, size, speed, seed):
        """An animated 3D noise at the point, 0..1 with 0.5 in the middle"""
        n = self.node("ShaderNodeTexNoise", noise_dimensions="4D")
        self.link(self.node("GeometryNodeInputPosition").outputs[0], n.inputs["Vector"])
        self.link(self.math("ADD", self.math("MULTIPLY", self.time(), speed), self.math("MULTIPLY", seed, 7.31)), n.inputs["W"])
        self.link(self.math("DIVIDE", 1.0, self.math("MAXIMUM", size, 0.001)), n.inputs["Scale"])
        n.inputs["Detail"].default_value = 1.0
        return n.outputs[0]

    def done(self, geo):
        self.link(geo, self.out.inputs["Geometry"])
        self.out.location = (self.x + 60, 0)
        return self.ng


def _patches(name):
    t = _Tree(name, "Only moving patches of the mesh burn", (
        ("Coverage", "Float", 0.4, 0.0, 1.0, "How much of the surface burns"),
        ("Patch Size", "Float", 0.4, 0.001, 1000.0, "How large the burning patches are"),
        ("Speed", "Float", 0.3, 0.0, 100.0, "How fast the patches change"),
        ("Softness", "Float", 0.1, 0.001, 1.0, "How gradual the edge of a patch is"),
        ("Detail", "Int", 4, 0, 6, "Subdivides the mesh, so it has enough points for the patches. Lower it for a mesh with many faces"),
        ("Seed", "Int", 0, 0, 9999, "Another number gives other patches")))
    i = t.inp.outputs
    sub = t.node("GeometryNodeSubdivideMesh")
    t.link(i["Geometry"], sub.inputs["Mesh"])
    t.link(i["Detail"], sub.inputs["Level"])
    n = t.noise(i["Patch Size"], i["Speed"], i["Seed"])
    edge = t.math("MULTIPLY_ADD", i["Coverage"], -0.6, 0.8)        # the noise stays within about 0.2 .. 0.8
    f = t.math("DIVIDE", t.math("SUBTRACT", n, edge), t.math("MAXIMUM", i["Softness"], 0.001), clamp=True)
    g = t.node("GeometryNodeGroup", node_tree=live.emitter_group())
    t.link(sub.outputs[0], g.inputs["Geometry"])
    for k in ("Fuel", "Smoke", "Heat", "Particles"):
        t.link(f, g.inputs[k])
    return t.done(g.outputs[0])


def _shell(name):
    t = _Tree(name, "A hollow ball with holes that open and move", (
        ("Radius", "Float", 0.5, 0.001, 1000.0, "Size of the ball"),
        ("Holes", "Float", 0.45, 0.0, 1.0, "How much of the ball is open"),
        ("Hole Size", "Float", 0.35, 0.001, 1000.0, "How large the holes are"),
        ("Speed", "Float", 0.25, 0.0, 100.0, "How fast the holes move"),
        ("Seed", "Int", 0, 0, 9999, "Another number gives other holes")))
    i = t.inp.outputs
    ball = t.node("GeometryNodeMeshIcoSphere")
    t.link(i["Radius"], ball.inputs["Radius"])
    ball.inputs["Subdivisions"].default_value = 5
    n = t.noise(i["Hole Size"], i["Speed"], i["Seed"])
    cmp = t.node("FunctionNodeCompare", data_type="FLOAT", operation="LESS_THAN")
    t.link(n, cmp.inputs[0])
    t.link(t.math("MULTIPLY_ADD", i["Holes"], 0.6, 0.2), cmp.inputs[1])
    cut = t.node("GeometryNodeDeleteGeometry", domain="FACE")
    t.link(ball.outputs["Mesh"], cut.inputs["Geometry"])
    t.link(cmp.outputs[0], cut.inputs["Selection"])
    return t.done(cut.outputs[0])


def _morph(name):
    t = _Tree(name, "A shape that changes between a box, a ball and a star", (
        ("Size", "Float", 0.5, 0.001, 1000.0, "Half the width of the shape"),
        ("Morph", "Float", 0.0, 0.0, 1.0, "The shape at the start: 0 is a box, about 0.5 a ball, 1 a star"),
        ("Speed", "Float", 0.25, 0.0, 100.0, "Changes per second, there and back. 0 keeps the shape of Morph"),
        ("Turn", "Float", 0.1, -100.0, 100.0, "Turns per second")))
    i = t.inp.outputs
    cube = t.node("GeometryNodeMeshCube")
    cube.inputs["Size"].default_value = (2.0, 2.0, 2.0)
    for k in ("Vertices X", "Vertices Y", "Vertices Z"):
        cube.inputs[k].default_value = 24
    pos = t.node("GeometryNodeInputPosition").outputs[0]
    # m = 0..1..0 over time, starting at Morph; p: the exponent of |x|^p + |y|^p + |z|^p = 1 (8 a box, 2 a ball, 0.6 a star)
    turn = t.math("MULTIPLY_ADD", i["Morph"], 0.5, t.math("MULTIPLY", t.time(), i["Speed"]))
    m = t.math("PINGPONG", t.math("MULTIPLY", turn, 2.0), 1.0)
    p = t.math("POWER", 8.0, t.math("MULTIPLY_ADD", m, -1.2457, 1.0))      # 8 ^ (1 .. -0.2457)
    sep = t.node("ShaderNodeSeparateXYZ")
    t.link(t.vec("ABSOLUTE", pos), sep.inputs[0])
    px, py, pz = (t.math("POWER", t.math("MAXIMUM", sep.outputs[k], 1e-4), p) for k in range(3))
    s = t.math("ADD", t.math("ADD", px, py), pz)
    r = t.math("POWER", s, t.math("DIVIDE", -1.0, p))
    sp = t.node("GeometryNodeSetPosition")
    t.link(cube.outputs["Mesh"], sp.inputs["Geometry"])
    t.link(t.vec("SCALE", pos, scale=t.math("MULTIPLY", r, i["Size"])), sp.inputs["Position"])
    rot = t.node("GeometryNodeTransform")
    ang = t.node("ShaderNodeCombineXYZ")
    t.link(t.math("MULTIPLY", t.math("MULTIPLY", t.time(), i["Turn"]), math.tau), ang.inputs["Z"])
    t.link(sp.outputs[0], rot.inputs["Geometry"])
    t.link(ang.outputs[0], rot.inputs["Rotation"])
    return t.done(rot.outputs[0])


def _spiral(name):
    t = _Tree(name, "A spiral tube that turns and can grow from the bottom up", (
        ("Radius", "Float", 0.5, 0.001, 1000.0, "Radius at the bottom"),
        ("Top Radius", "Float", 0.2, 0.0, 1000.0, "Radius at the top"),
        ("Height", "Float", 1.2, 0.0, 1000.0, "How tall it is. 0 is a flat spiral"),
        ("Turns", "Float", 3.0, 0.1, 100.0, "How many times it goes around"),
        ("Thickness", "Float", 0.04, 0.001, 1000.0, "Radius of the tube"),
        ("Speed", "Float", 0.3, -100.0, 100.0, "Turns per second"),
        ("Grow Time", "Float", 0.0, 0.0, 1000.0, "Seconds until the whole spiral burns, from the bottom up. 0 burns all of it at once")))
    i = t.inp.outputs
    sp = t.node("GeometryNodeCurveSpiral")
    for a, b in (("Rotations", "Turns"), ("Start Radius", "Radius"), ("End Radius", "Top Radius"), ("Height", "Height")):
        t.link(i[b], sp.inputs[a])
    sp.inputs["Resolution"].default_value = 48
    trim = t.node("GeometryNodeTrimCurve")
    t.link(sp.outputs[0], trim.inputs["Curve"])
    grow = t.math("DIVIDE", t.math("ADD", t.time(), 0.02), t.math("MAXIMUM", i["Grow Time"], 0.001), clamp=True)
    t.link(grow, next(k for k in trim.inputs if k.name == "End" and k.enabled))
    ring = t.node("GeometryNodeCurvePrimitiveCircle")
    ring.inputs["Resolution"].default_value = 8
    t.link(i["Thickness"], next(k for k in ring.inputs if k.name == "Radius" and k.enabled))
    tube = t.node("GeometryNodeCurveToMesh")
    t.link(trim.outputs[0], tube.inputs["Curve"])
    t.link(ring.outputs[0], tube.inputs["Profile Curve"])
    tube.inputs["Fill Caps"].default_value = True
    rot = t.node("GeometryNodeTransform")
    ang = t.node("ShaderNodeCombineXYZ")
    t.link(t.math("MULTIPLY", t.math("MULTIPLY", t.time(), i["Speed"]), math.tau), ang.inputs["Z"])
    t.link(tube.outputs[0], rot.inputs["Geometry"])
    t.link(ang.outputs[0], rot.inputs["Rotation"])
    return t.done(rot.outputs[0])


KINDS = {   # id: (group and object name, menu name, tip, icon, makes the group, height above the 3D cursor)
    "PATCHES": ("Burning Patches", "Burning Patches", "Only moving patches burn. On the selected meshes, or on a new ball", "MOD_NOISE", _patches, 0.5),
    "SHELL": ("Burning Shell", "Hollow Shell", "A hollow ball with holes that open and move", "MESH_ICOSPHERE", _shell, 0.5),
    "MORPH": ("Morphing Shape", "Morphing Shape", "Changes between a box, a ball and a star while it turns", "MOD_CAST", _morph, 0.5),
    "SPIRAL": ("Burning Spiral", "Spiral", "A spiral tube that turns; it can also grow from the bottom up", "FORCE_VORTEX", _spiral, 0.05),
}


def shape_group(kind):
    """The Geometry Nodes group of this kind, made once per file"""
    name, make = KINDS[kind][0], KINDS[kind][4]
    for ng in bpy.data.node_groups:
        if ng.bl_idname == "GeometryNodeTree" and ng.name.split(".")[0] == name and ng.get("sloppy_fire_shape") == VERSION:
            return ng
    return make(name)


class SLOPPYFIRE_OT_live_add_shape(bpy.types.Operator):
    bl_idname = "sloppy_fire.live_add_shape"
    bl_label = "Add Shape"
    bl_description = ("Add a ready-made moving emitter at the 3D cursor. It joins the selected fire, or gets a new fire when there is none. "
                      "Its settings are in the modifier")
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(name="Shape", items=[(k, v[1], v[2], v[3], n) for n, (k, v) in enumerate(KINDS.items())])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        name, _label, _tip, _icon, _make, lift = KINDS[self.kind]
        domain = live.find_live_domain(context)
        obs = []
        if self.kind == "PATCHES":                               # a modifier for the meshes at hand
            obs = [o for o in context.selected_objects if o.type == "MESH" and not o.get(live.LIVE_TAG)]
        ng = shape_group(self.kind)
        if not obs:
            me = bpy.data.meshes.new(name)
            if self.kind == "PATCHES":
                import bmesh
                bm = bmesh.new()
                bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.5)
                bm.to_mesh(me)
                bm.free()
            ob = bpy.data.objects.new(name, me)
            ob.location = context.scene.cursor.location
            ob.location.z += lift
            context.collection.objects.link(ob)
            obs = [ob]
        for o in obs:
            if not any(m.type == "NODES" and m.node_group == ng for m in o.modifiers):
                o.modifiers.new(name, "NODES").node_group = ng
        context.view_layer.update()
        for o in context.selected_objects:
            o.select_set(False)
        for o in obs:
            o.select_set(True)
        context.view_layer.objects.active = obs[0]
        if domain is None:
            return bpy.ops.sloppy_fire.live_start()
        have = set(domain.get("emitters", []))
        for o in obs:
            o[live.LIVE_TAG + "_emitter"] = domain.name
        domain["emitters"] = list(domain.get("emitters", [])) + [o.name for o in obs if o.name not in have]
        live.new_sim(domain, live.fire_settings(domain), refit=True)
        live._redraw()
        return {"FINISHED"}


def register():
    bpy.utils.register_class(SLOPPYFIRE_OT_live_add_shape)


def unregister():
    bpy.utils.unregister_class(SLOPPYFIRE_OT_live_add_shape)
