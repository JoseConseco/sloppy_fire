"""Scenes of the 'What's new in 0.3' video. Load in the nested Blender, then call one scene function per part:
    exec(open('promo/whatsnew_scenes.py').read()); scene_dye()
Every scene clears the file, builds its objects, starts a live fire and frames the view (3/4 from slightly above)."""

import math
import sys

import bpy
from mathutils import Euler

import agent_lib as agent

L = sys.modules["bl_ext.user_default.sloppy_fire.live"]
SC = bpy.context.scene
S = SC.sloppy_fire


def _clear():
    L._PLAYING.clear()
    for n in list(L.SIMS):
        L.SIMS.pop(n).free()
    L.BAKED.clear()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for d in (bpy.data.meshes, bpy.data.volumes, bpy.data.materials, bpy.data.node_groups, bpy.data.actions):
        for x in list(d):
            if x.users == 0:
                d.remove(x)
    SC.sloppy_fire_psystems.clear()
    S.live_follow = S.live_fit_path = False
    S.live_follow_object = None
    S.live_pixelate = 0
    S.live_ray_quality = 1.0
    S.live_show_bake = True
    for k in ("live_filter_sharpen", "live_filter_motion_blur", "live_filter_modulation"):
        setattr(S, k, 0.0)
    S.live_filter_dilate = 0
    S.live_slice = "NONE"
    SC.frame_start, SC.frame_end = 1, 120
    SC.frame_set(1)


def _mat(name, col):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*col, 1.0)
    return m


def _logs():
    logs = []
    for k in range(4):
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
    ob = bpy.context.active_object
    ob.name = "Logs"
    ob.data.materials.append(_mat("Wood", (0.18, 0.1, 0.05)))
    return ob


def _start(objs, cat, preset, look=None):
    S.live_preset_category = cat
    sys.modules["bl_ext.user_default.sloppy_fire.live"].apply_preset(S, preset)
    if look:
        S.live_look = look
    with agent.ctx():
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.sloppy_fire.live_start()
    L._PLAYING.clear()                     # the recorder steps the fire itself, once per video frame
    dom = next(o for o in bpy.data.objects if o.get(L.LIVE_TAG))
    dom.select_set(False)
    bpy.context.view_layer.objects.active = dom
    return dom


def _view(loc, dist, elev=14.0, azim=18.0):
    sp = next(a for a in bpy.context.window.screen.areas if a.type == "VIEW_3D").spaces.active
    rv = sp.region_3d
    rv.view_perspective = "PERSP"
    rv.view_rotation = Euler((math.radians(90 - elev), 0, math.radians(azim))).to_quaternion()
    rv.view_location = loc
    rv.view_distance = dist
    sp.shading.type = "SOLID"


def _warm(n):
    for _ in range(n):
        for name in list(L.SIMS):
            L.SIMS[name].step(S, 1 / 24)


def scene_intro():
    _clear()
    logs = _logs()
    _start([logs], "FIRE", "CAMPFIRE")
    _warm(40)
    _view((0.2, 0, 1.9), 9.5)
    _playing()


def scene_dye():
    _clear()
    objs = []
    for x, col in ((-0.9, (1.0, 0.15, 0.1)), (0.9, (0.15, 0.4, 1.0))):
        with agent.ctx():
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(x, 0, 0.35))
        o = bpy.context.active_object
        o.sloppy_fire_dye = True
        o.sloppy_fire_dye_color = col
        o.data.materials.append(_mat("Grey", (0.3, 0.3, 0.3)))
        objs.append(o)
    _start(objs, "SMOKE", "SMOKE")
    S.live_smoke_density = max(S.live_smoke_density, 0.6)
    _warm(30)
    _view((0, 0, 1.8), 7.0)
    _playing()


def scene_follow():
    _clear()
    with agent.ctx():
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.3, location=(-2.5, 0, 1.2))
    rock = bpy.context.active_object
    rock.name = "Meteor"
    rock.data.materials.append(_mat("Rock", (0.08, 0.06, 0.05)))
    ed = bpy.context.preferences.edit
    old = ed.keyframe_new_interpolation_type
    ed.keyframe_new_interpolation_type = "LINEAR"
    rock.keyframe_insert("location", frame=1)
    rock.location = (2.5, 0, 1.2)
    rock.keyframe_insert("location", frame=120)
    ed.keyframe_new_interpolation_type = old
    SC.frame_set(1)
    S.live_follow = True
    _start([rock], "FIRE", "CAMPFIRE")
    S.live_follow = True
    S.live_width = 7.0
    S.live_height = 4.0
    S.live_smoke_amount = 2.5
    S.live_fuel = 1.6
    L.new_sim(next(o for o in bpy.data.objects if o.get(L.LIVE_TAG)), S, refit=True)
    _view((0, 0, 1.8), 9.0, elev=10, azim=8)
    _playing(frames=True)


def scene_particles():
    _clear()
    logs = _logs()
    _start([logs], "FIRE", "BONFIRE")
    S.live_particles = "SPARKS"
    S.live_particle_rate = 260.0
    a = SC.sloppy_fire_psystems.add()
    a.live_particles = "EMBERS"
    a.live_particle_rate = 120.0
    b = SC.sloppy_fire_psystems.add()
    b.live_particles = "ASH"
    b.live_particle_rate = 160.0
    _warm(40)
    _view((0.2, 0, 2.4), 12.0)
    _playing()


def scene_eddies():
    _clear()
    logs = _logs()
    _start([logs], "FIRE", "CAMPFIRE")
    S.live_smoke_amount = 2.5
    S.live_smoke_density = 0.8
    with agent.ctx():
        SC.cursor.location = (0, 0, 3.0)
        bpy.ops.sloppy_fire.live_add_force(kind="EDDIES")
    e = bpy.context.active_object
    e.empty_display_size = 1.6
    f = e.sloppy_fire_force
    f.strength = 40.0
    f.count = 6
    SC.cursor.location = (0, 0, 0)
    dom = next(o for o in bpy.data.objects if o.get(L.LIVE_TAG))
    bpy.context.view_layer.objects.active = dom
    _warm(30)
    _view((0.2, 0, 2.4), 12.0)
    _playing()


def scene_pixel():
    _clear()
    logs = _logs()
    _start([logs], "FIRE", "CAMPFIRE", look="TOON")
    S.live_pixelate = 10
    _warm(60)
    _view((0.2, 0, 1.6), 6.5)
    _playing()


def _playing(frames=False):
    """The recorder's step: run every live fire one step per video frame (and the timeline with it, for animations)"""
    bpy.app.driver_namespace["tf_rec_frames"] = frames
    L._redraw()
