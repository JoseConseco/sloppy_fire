"""Smoke test: start every Sloppy Fire preset and check the simulation produces fire.

How to run: open Blender WITH a window (a GPU is needed, not --background), with the
Sloppy Fire add-on enabled.  Open this file in the Text Editor and press Run Script,
or send it to Blender through the MCP / socket.  Results go to the system console.
Set ONLY = ["CAMPFIRE", "TORCH"] to test just some presets.
WARNING: it deletes all objects in the current scene except "Light" and "Camera".
"""
import sys
import traceback

import bpy
import numpy as np

ONLY = None          # None = all presets, or a list of preset keys
FRAMES = 10          # frames to simulate
EXTRA_FRAMES = 20    # more frames for a preset that is still empty


def find_module():
    for name in ("bl_ext.user_default.sloppy_fire.live", "sloppy_fire.live"):
        if name in sys.modules:
            return sys.modules[name]
    for name, mod in sys.modules.items():
        if name.endswith("sloppy_fire.live") and hasattr(mod, "PRESETS"):
            return mod
    raise RuntimeError("sloppy_fire.live is not loaded - enable the add-on first")


live = find_module()
sc = bpy.context.scene
s = sc.sloppy_fire


def clear_scene():
    live._PLAYING.clear()
    for d in [o for o in sc.objects if o.get(live.LIVE_TAG)]:
        live.SIMS.pop(d.name, None)
    for o in list(sc.objects):
        if o.name not in ("Light", "Camera"):
            bpy.data.objects.remove(o)
    for o in bpy.context.selected_objects:
        o.select_set(False)


def step(sim, frames):
    for _ in range(frames):
        for _ in range(s.live_substeps):
            sim.step(s, 1 / 24 * s.live_speed / s.live_substeps)


def total(sim):
    """Return (finite, sum of absolute values over all four channels)."""
    a = np.asarray(sim.read_scalars(), dtype=np.float64)
    return bool(np.isfinite(a).all()), float(np.abs(a).sum())


def run_one(key):
    cat = live.PRESETS[key][0]
    clear_scene()
    s.live_show_status = False
    s.live_timeline_play = False
    s.live_preset_category = cat
    live.apply_preset(s, key)
    sc.cursor.location = (0, 0, 0)
    bpy.ops.sloppy_fire.live_start()          # nothing selected -> makes its own domain
    live._PLAYING.clear()
    w = bpy.context.window
    with bpy.context.temp_override(window=w, screen=w.screen):
        if w.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
    dom = next((o for o in sc.objects if o.get(live.LIVE_TAG)), None)
    if dom is None:
        return "no domain object was created"
    sim = live.SIMS.get(dom.name)
    if sim is None:
        return "no simulation for " + dom.name
    step(sim, FRAMES)
    finite, amount = total(sim)
    if finite and amount == 0.0:
        step(sim, EXTRA_FRAMES)              # slow starters get more time
        finite, amount = total(sim)
    if not finite:
        return "grid has NaN or inf"
    if amount == 0.0:
        return "grid is all zero after %d frames" % (FRAMES + EXTRA_FRAMES)
    return None


def main():
    keys = [k for k in live.PRESETS if ONLY is None or k in ONLY]
    unknown = [k for k in (ONLY or []) if k not in live.PRESETS]
    failures = [(k, "unknown preset key") for k in unknown]
    n_pass = 0
    for key in keys:
        try:
            reason = run_one(key)
        except Exception:
            reason = "exception: " + traceback.format_exc().strip().splitlines()[-1]
        if reason is None:
            n_pass += 1
            print("PASS", key)
        else:
            failures.append((key, reason))
            print("FAIL", key, reason)
    try:
        clear_scene()
    except Exception:
        pass
    print("SMOKE %d / %d" % (n_pass, len(keys) + len(unknown)))
    if failures:
        print("Failures:")
        for k, r in failures:
            print("  ", k, "-", r)


main()
