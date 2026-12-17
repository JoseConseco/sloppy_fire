"""Make Fire: turns the selected meshes into fire emitters inside a new gas domain with a fire material."""

import os
import tempfile

import bpy
from mathutils import Vector

DOMAIN_TAG = "turbo_fire_domain"  # custom property that marks a domain made by this add-on
FLOW_TAG = "turbo_fire_flow"
NODE_FLAME_STRENGTH = "TF Flame Strength"  # node names we set ourselves (looked up by the panel)
NODE_FLAME_RAMP = "TF Flame Color"
NODE_DENSITY = "TF Smoke Density"


# ---------------------------------------------------------------- settings (used when making a new fire)
class TURBOFIRE_PG_settings(bpy.types.PropertyGroup):
    style: bpy.props.EnumProperty(
        name="Style",
        items=[
            ("BOTH", "Fire + Smoke", "Flames that leave smoke behind"),
            ("FIRE", "Fire", "Flames only"),
            ("SMOKE", "Smoke", "Smoke only"),
        ],
        default="BOTH",
    )
    resolution: bpy.props.IntProperty(
        name="Resolution", description="Voxels along the longest side of the domain. Higher = finer and slower",
        default=64, min=16, soft_max=256,
    )
    height: bpy.props.FloatProperty(
        name="Height", description="Domain height, in multiples of the emitter size", default=4.0, min=1.0, soft_max=10.0,
    )
    fuel: bpy.props.FloatProperty(name="Fuel", description="How much fuel the emitter gives off", default=1.0, min=0.0, soft_max=5.0)
    flame_strength: bpy.props.FloatProperty(
        name="Brightness", description="Emission strength of the flames", default=3.0, min=0.0, soft_max=100.0,
    )
    smoke_density: bpy.props.FloatProperty(
        name="Smoke Density", description="How thick the smoke renders", default=2.0, min=0.0, soft_max=50.0,
    )


# ---------------------------------------------------------------- helpers
def _world_bounds(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def _cache_dir(name):
    base = bpy.path.abspath("//") if bpy.data.filepath else tempfile.gettempdir()
    return os.path.join(base, "turbo_fire_cache", bpy.path.clean_name(name))


def _fire_material(name, flame_strength, smoke_density):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.location = (300, 0)
    # Principled Volume reads the "density" grid itself (Density Attribute defaults to "density")
    vol.inputs["Density"].default_value = smoke_density
    vol.inputs["Color"].default_value = (0.25, 0.25, 0.25, 1.0)

    # the flame grid drives the emission colour (ramp) and brightness (multiply)
    flame = nt.nodes.new("ShaderNodeAttribute")
    flame.location = (-500, -150)
    flame.attribute_type = "GEOMETRY"
    flame.attribute_name = "flame"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.name = ramp.label = NODE_FLAME_RAMP
    ramp.location = (-250, -50)
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.0, 0.0, 0.0, 1.0)
    els[1].position, els[1].color = 1.0, (1.0, 0.55, 0.15, 1.0)
    mid = els.new(0.3)
    mid.color = (0.9, 0.12, 0.01, 1.0)
    mul = nt.nodes.new("ShaderNodeMath")
    mul.name = mul.label = NODE_FLAME_STRENGTH
    mul.location = (-250, -300)
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = flame_strength

    nt.links.new(flame.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(flame.outputs["Fac"], mul.inputs[0])
    nt.links.new(ramp.outputs["Color"], vol.inputs["Emission Color"])
    nt.links.new(mul.outputs["Value"], vol.inputs["Emission Strength"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    vol.name = vol.label = NODE_DENSITY
    return mat


def find_domain(context):
    """The Turbo Fire domain the user is working on: the active object, or the domain of the active emitter."""
    ob = context.active_object
    if ob and ob.get(DOMAIN_TAG):
        return ob
    if ob and ob.get(FLOW_TAG):
        return bpy.data.objects.get(ob[FLOW_TAG])
    return None


def fluid_mod(ob):
    return next((m for m in ob.modifiers if m.type == "FLUID"), None)


# ---------------------------------------------------------------- operators
class TURBOFIRE_OT_make_fire(bpy.types.Operator):
    bl_idname = "turbo_fire.make_fire"
    bl_label = "Make Fire"
    bl_description = "Set the selected meshes on fire: adds a smoke domain around them with a fire material"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(o.type == "MESH" for o in context.selected_objects)

    def execute(self, context):
        s = context.scene.turbo_fire
        emitters = [o for o in context.selected_objects if o.type == "MESH" and not o.get(DOMAIN_TAG)]
        if not emitters:
            self.report({"WARNING"}, "Select at least one mesh (not a fire domain)")
            return {"CANCELLED"}

        context.view_layer.update()  # fresh matrix_world of the emitters
        # domain box: around the emitters, taller above them so the flames can rise
        lo, hi = _world_bounds(emitters)
        size = hi - lo
        span = max(size.x, size.y, size.z, 0.1)
        half_xy = span * 1.25
        center = (lo + hi) / 2
        z0 = lo.z - span * 0.25
        z1 = hi.z + span * s.height

        bpy.ops.mesh.primitive_cube_add(location=(center.x, center.y, (z0 + z1) / 2))
        domain = context.active_object
        domain.name = f"{emitters[0].name}_Fire"
        domain.scale = (half_xy, half_xy, (z1 - z0) / 2)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)  # fluid domains want scale 1
        domain.display_type = "WIRE"
        domain.hide_render = False
        domain[DOMAIN_TAG] = True
        domain["turbo_fire_style"] = s.style

        mod = domain.modifiers.new("Fluid", "FLUID")
        mod.fluid_type = "DOMAIN"
        ds = mod.domain_settings
        ds.domain_type = "GAS"
        ds.resolution_max = s.resolution
        ds.use_adaptive_domain = False
        ds.cache_type = "REPLAY"  # simulates while the timeline plays, no bake needed to see it
        ds.cache_frame_start = context.scene.frame_start
        ds.cache_frame_end = context.scene.frame_end
        ds.cache_directory = _cache_dir(domain.name)
        ds.vorticity = 0.1
        ds.flame_vorticity = 0.5
        domain.data.materials.append(_fire_material(f"{domain.name}_Mat", s.flame_strength, s.smoke_density))

        for ob in emitters:
            m = fluid_mod(ob) or ob.modifiers.new("Fluid", "FLUID")
            m.fluid_type = "FLOW"
            fs = m.flow_settings
            fs.flow_type = s.style
            fs.flow_behavior = "INFLOW"
            fs.flow_source = "MESH"
            fs.surface_distance = 1.0  # emit around thin / flat meshes too
            if s.style != "SMOKE":
                fs.fuel_amount = s.fuel
            ob[FLOW_TAG] = domain.name

        context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        domain.select_set(True)
        context.view_layer.objects.active = domain
        context.scene.frame_set(context.scene.frame_start)
        self.report({"INFO"}, f"Fire domain '{domain.name}' made: press Play in the timeline to simulate")
        return {"FINISHED"}


class TURBOFIRE_OT_remove_fire(bpy.types.Operator):
    bl_idname = "turbo_fire.remove_fire"
    bl_label = "Remove Fire"
    bl_description = "Delete the fire domain and turn its emitters back into plain meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return find_domain(context) is not None

    def execute(self, context):
        domain = find_domain(context)
        name = domain.name
        for ob in bpy.data.objects:
            if ob.get(FLOW_TAG) == name:
                m = fluid_mod(ob)
                if m:
                    ob.modifiers.remove(m)
                del ob[FLOW_TAG]
        mats = [m for m in domain.data.materials if m]
        mesh = domain.data
        bpy.data.objects.remove(domain)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        for m in mats:
            if m.users == 0:
                bpy.data.materials.remove(m)
        self.report({"INFO"}, f"Removed '{name}'")
        return {"FINISHED"}


# ---------------------------------------------------------------- panel
class TURBOFIRE_PT_main(bpy.types.Panel):
    bl_label = "Mantaflow Fire"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Turbo Fire"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        domain = find_domain(context)

        if domain is None:
            s = context.scene.turbo_fire
            col = layout.column()
            col.prop(s, "style")
            col.prop(s, "resolution")
            col.prop(s, "height")
            if s.style != "SMOKE":
                col.prop(s, "fuel")
                col.prop(s, "flame_strength")
            col.prop(s, "smoke_density")
            layout.operator(TURBOFIRE_OT_make_fire.bl_idname, icon="FORCE_FORCE")
            return

        # an existing fire: edit it live
        mod = fluid_mod(domain)
        layout.label(text=domain.name, icon="MOD_FLUIDSIM")
        if mod:
            ds = mod.domain_settings
            col = layout.column()
            col.prop(ds, "resolution_max", text="Resolution")
            col.prop(ds, "vorticity")
            if domain.get("turbo_fire_style", "BOTH") != "SMOKE":
                col.prop(ds, "flame_vorticity", text="Flame Swirl")
                col.prop(ds, "burning_rate")
                col.prop(ds, "flame_smoke", text="Flame Smoke")
        mat = domain.active_material
        if mat and mat.node_tree:
            nodes = mat.node_tree.nodes
            col = layout.column()
            has_flame = domain.get("turbo_fire_style", "BOTH") != "SMOKE"
            if has_flame and NODE_FLAME_STRENGTH in nodes:
                col.prop(nodes[NODE_FLAME_STRENGTH].inputs[1], "default_value", text="Brightness")
            if NODE_DENSITY in nodes:
                col.prop(nodes[NODE_DENSITY].inputs["Density"], "default_value", text="Smoke Density")
            if has_flame and NODE_FLAME_RAMP in nodes:
                layout.label(text="Flame Color")
                layout.template_color_ramp(nodes[NODE_FLAME_RAMP], "color_ramp")
        layout.operator(TURBOFIRE_OT_remove_fire.bl_idname, icon="TRASH")


from .live import LIVE_PROPS  # noqa: E402 - the live GPU settings live in the same property group

TURBOFIRE_PG_settings.__annotations__.update(LIVE_PROPS)
from .sprites import SPRITE_PROPS  # noqa: E402
TURBOFIRE_PG_settings.__annotations__.update(SPRITE_PROPS)

classes = (TURBOFIRE_PG_settings, TURBOFIRE_OT_make_fire, TURBOFIRE_OT_remove_fire, TURBOFIRE_PT_main)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.turbo_fire = bpy.props.PointerProperty(type=TURBOFIRE_PG_settings)


def unregister():
    del bpy.types.Scene.turbo_fire
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
