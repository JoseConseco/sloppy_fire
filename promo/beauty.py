"""Beauty shots for the promo page, made with Turbo Fire itself.

blender --background --factory-startup --python promo/beauty.py -- SCENE OUT [--still FRAME] [--res 96] [--samples 64] [--frames 1-120]
SCENE: campfire | monkey | torch
Writes OUT.png (still) or OUT_####.png (animation). The add-on is enabled from the user's extensions folder.
"""

import argparse
import math
import sys

import bpy
from mathutils import Vector

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("out")
ap.add_argument("--still", type=int, default=0)
ap.add_argument("--frames", default="1-120")
ap.add_argument("--res", type=int, default=96)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--size", default="1280x720")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])

bpy.ops.preferences.addon_enable(module="bl_ext.user_default.turbo_fire")
sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
f0, f1 = (int(x) for x in a.frames.split("-"))
sc.frame_start, sc.frame_end = 1, max(f1, a.still)


def mat(name, color, rough=0.6, emit=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    return m


def add(op, name, m=None, **kw):
    op(**kw)
    o = bpy.context.active_object
    o.name = name
    if m:
        o.data.materials.append(m)
    return o


ground_m = mat("Ground", (0.05, 0.045, 0.04), 0.9)
add(bpy.ops.mesh.primitive_plane_add, "Ground", ground_m, size=400)

emitters = []
if a.scene == "campfire":
    wood = mat("Wood", (0.09, 0.05, 0.03), 0.8)
    stone = mat("Stone", (0.18, 0.17, 0.16), 0.7)
    for i in range(5):  # logs in a teepee: base on a ring, tops meeting above the centre
        ang = i / 5 * math.tau + 0.3
        base = Vector((math.cos(ang) * 0.42, math.sin(ang) * 0.42, 0.05))
        top = Vector((math.cos(ang) * 0.05, math.sin(ang) * 0.05, 0.62))
        d = top - base
        log = add(bpy.ops.mesh.primitive_cylinder_add, f"Log{i}", wood, radius=0.065, depth=d.length * 1.1, location=(base + top) / 2)
        log.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        emitters.append(log)
    for i in range(12):
        ang = i / 12 * math.tau
        st = add(bpy.ops.mesh.primitive_ico_sphere_add, f"Stone{i}", stone, radius=0.12, subdivisions=3,
                 location=(math.cos(ang) * 0.75, math.sin(ang) * 0.75, 0.06))
        st.scale = (1.3, 1.0, 0.7)
        bpy.ops.object.shade_smooth()
    cam_loc, cam_look, lens = (0, -4.6, 1.1), (0, 0, 1.0), 45
elif a.scene == "monkey":
    m = add(bpy.ops.mesh.primitive_monkey_add, "Suzanne", mat("Char", (0.03, 0.03, 0.03), 0.5), size=1.0, location=(0, 0, 0.75))
    m.rotation_euler = (math.radians(-10), 0, 0)
    m.modifiers.new("Smooth", "SUBSURF").levels = 2
    bpy.ops.object.shade_smooth()
    emitters.append(m)
    cam_loc, cam_look, lens = (0, -7.6, 1.5), (0, 0, 1.75), 50
elif a.scene == "torch":
    metal = mat("Metal", (0.35, 0.3, 0.25), 0.35)
    metal.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
    add(bpy.ops.mesh.primitive_cylinder_add, "Handle", mat("Wood", (0.12, 0.07, 0.04), 0.7), radius=0.05, depth=1.2, location=(0, 0, 0.6))
    add(bpy.ops.mesh.primitive_cone_add, "Cup", metal, radius1=0.08, radius2=0.16, depth=0.2, location=(0, 0, 1.25))
    head = add(bpy.ops.mesh.primitive_uv_sphere_add, "Rag", mat("Rag", (0.1, 0.08, 0.05), 0.9), radius=0.13, location=(0, 0, 1.38))
    head.scale = (1.6, 1.6, 0.9)
    head.modifiers.new("Smooth", "SUBSURF").levels = 2
    bpy.ops.object.shade_smooth()
    emitters.append(head)
    cam_loc, cam_look, lens = (0.6, -5.6, 1.4), (0, 0, 2.0), 50
else:
    raise SystemExit(f"unknown scene {a.scene}")

# --- Turbo Fire
for o in bpy.data.objects:
    o.select_set(o in emitters)
bpy.context.view_layer.objects.active = emitters[0]
s = sc.turbo_fire
s.resolution = a.res
s.height = 3.5 if a.scene != "monkey" else 2.0
s.flame_strength = 4.0
s.smoke_density = 0.6
if a.scene == "torch":
    s.fuel = 2.0
    s.height = 6.0
    s.smoke_density = 0.3
bpy.ops.turbo_fire.make_fire()
domain = bpy.context.active_object
ds = domain.modifiers["Fluid"].domain_settings
ds.cache_directory = f"/tmp/turbo_fire_promo_cache/{a.scene}_{a.res}"
ds.flame_vorticity = 1.0 if a.scene == "torch" else 0.8
vol = next(n for n in domain.active_material.node_tree.nodes if n.type == "PRINCIPLED_VOLUME")
vol.inputs["Color"].default_value = (0.04, 0.04, 0.04, 1)

# --- camera, world, render
cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = lens
cam = bpy.data.objects.new("Cam", cam_data)
sc.collection.objects.link(cam)
cam.location = cam_loc
look = cam.location.copy()

cam.rotation_euler = (Vector(cam_look) - look).to_track_quat("-Z", "Y").to_euler()
sc.camera = cam
sc.world = sc.world or bpy.data.worlds.new("World")
sc.world.use_nodes = True
bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.0008, 0.001, 0.0018, 1)
fill = bpy.data.lights.new("Moon", "SUN")
fill.energy = 0.08
fill.color = (0.6, 0.7, 1.0)
fo = bpy.data.objects.new("Moon", fill)
fo.rotation_euler = (math.radians(50), 0, math.radians(-40))
sc.collection.objects.link(fo)
glow = bpy.data.lights.new("Glow", "POINT")  # warm bounce light the flames would cast, steadier than volume emission alone
glow.energy, glow.color, glow.shadow_soft_size = 60, (1.0, 0.45, 0.15), 0.3
go = bpy.data.objects.new("Glow", glow)
go.location = (0, 0, 0.6 if a.scene == "campfire" else 1.6 if a.scene == "torch" else 1.0)
sc.collection.objects.link(go)

r = sc.render
r.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for dev_type in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = dev_type
        prefs.get_devices()
        if any(d.type == dev_type for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == dev_type
            sc.cycles.device = "GPU"
            break
    except TypeError:
        pass
sc.cycles.samples = a.samples
sc.cycles.use_denoising = True
sc.cycles.volume_step_rate = 2.0
w, h = (int(x) for x in a.size.split("x"))
r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = next((i.identifier for i in sc.view_settings.bl_rna.properties["look"].enum_items if "Punchy" in i.identifier), "None")
r.image_settings.file_format = "PNG"

# --- simulate (replay cache: stepping the frames fills the cache), then render
last = a.still or f1
for f in range(1, last + 1):
    sc.frame_set(f)
print("device", sc.cycles.device, prefs.compute_device_type, flush=True)
if a.still:
    sc.frame_set(a.still)
    r.filepath = a.out
    bpy.ops.render.render(write_still=True)
else:
    sc.frame_start, sc.frame_end = f0, f1
    r.filepath = a.out + "_"
    bpy.ops.render.render(animation=True)
print("done", flush=True)
