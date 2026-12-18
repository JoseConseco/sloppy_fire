"""Render a thumbnail of every live preset into thumbs/<PRESET>.png (run inside Blender with the add-on enabled).
Dev tool: python3 agent_exec.py --file promo/make_thumbs.py in the agent's nested Blender session"""
import os
import sys

import bpy
import numpy as np

live = sys.modules["bl_ext.user_default.turbo_fire.live"]
sprites = sys.modules["bl_ext.user_default.turbo_fire.sprites"]
OUT = os.path.join(os.path.dirname(live.__file__), "thumbs")
SIZE = 160
BG = np.array((0.035, 0.035, 0.04), np.float32)
ONLY = os.environ.get("TF_THUMBS_ONLY", "")


def scene_setup(cat="FIRE"):
    """An emitter shaped like the one Turbo Fire makes at the 3D cursor for this category (a 1 m cube for fire, smoke ...)"""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    s = bpy.context.scene.turbo_fire
    if cat in ("CLOUD", "LIQUID"):
        s["live_preset_category"] = [c[0] for c in live.CATEGORIES].index(cat)   # no preset change yet
        bpy.context.scene.cursor.location = (0, 0, 0)
        em = live._new_emitter(bpy.context, s)
    else:
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0.5), scale=(0.5, 0.5, 0.5))
        em = bpy.context.active_object
    bpy.ops.object.select_all(action="DESELECT")
    em.select_set(True)
    bpy.context.view_layer.objects.active = em
    bpy.ops.turbo_fire.live_start()
    live._PLAYING.clear()
    return next(o for o in bpy.data.objects if o.get(live.LIVE_TAG))


def main():
    os.makedirs(OUT, exist_ok=True)
    sc = bpy.context.scene
    s = sc.turbo_fire
    sc.turbo_fire_psystems.clear()
    s.live_follow = s.live_fit_path = False
    dom, shape = None, None
    view = sc.view_settings.view_transform
    sc.view_settings.view_transform = "Standard"      # small icons read better with saturated colours than with AgX
    for key, (cat, name, _desc, _over) in live.PRESETS.items():
        if ONLY and key not in ONLY.split(","):
            continue
        want = cat if cat in ("CLOUD", "LIQUID") and key != "DAM_BREAK" else "CUBE"
        if want != shape:
            dom, shape = scene_setup(cat), want
        s.live_preset_category = cat
        s.live_preset = key                       # applies the preset and restarts
        s.live_resolution = 96
        sim = live.new_sim(dom, s, refit=True)
        burst = s.live_emit_duration > 0.0
        steps = int(min(60, s.live_emit_duration * 24 + 22)) if burst else (130 if cat in ("SMOKE", "CLOUD", "LIQUID") else 90)
        if cat == "LIQUID":
            steps = 110 if burst else 130                 # a drop or a dam break needs time to sink or surge
        for _ in range(steps):
            sim.step(s, 1.0 / 24.0 * s.live_speed)
        b = sprites._content_bounds(sim, s) or (0.0, 0.0, 1.0, 1.0)
        persp, eye, *_ = sprites._front_view(dom, sim, b, 1.0)
        px = sprites._render(dom.name, sim, dom, s, persp, eye, SIZE, SIZE)
        px[..., :3] += BG * (1.0 - px[..., 3:4])     # over a dark background (the colours are premultiplied)
        px[..., 3] = 1.0
        sprites._save(os.path.join(OUT, f"{key}.png"), px, "PNG", True, sc)
        print("THUMB", key, steps, sim.N)
    sc.view_settings.view_transform = view


main()
