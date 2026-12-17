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


def scene_setup():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0.5), scale=(0.5, 0.5, 0.5))
    cube = bpy.context.active_object
    bpy.ops.object.select_all(action="DESELECT")
    cube.select_set(True)
    bpy.context.view_layer.objects.active = cube
    bpy.ops.turbo_fire.live_start()
    live._PLAYING.clear()
    return next(o for o in bpy.data.objects if o.get(live.LIVE_TAG)), cube


def main():
    os.makedirs(OUT, exist_ok=True)
    sc = bpy.context.scene
    s = sc.turbo_fire
    sc.turbo_fire_psystems.clear()
    s.live_follow = s.live_fit_path = False
    dom, _cube = scene_setup()
    view = sc.view_settings.view_transform
    sc.view_settings.view_transform = "Standard"      # small icons read better with saturated colours than with AgX
    for key, (cat, name, _desc, _over) in live.PRESETS.items():
        if ONLY and key not in ONLY.split(","):
            continue
        s.live_preset_category = cat
        s.live_preset = key                       # applies the preset and restarts
        s.live_resolution = 96
        sim = live.new_sim(dom, s, refit=True)
        burst = s.live_emit_duration > 0.0
        steps = int(min(60, s.live_emit_duration * 24 + 22)) if burst else (130 if cat == "SMOKE" else 90)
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
