"""Files made while the add-on was called Turbo Fire: their fire settings are stored under the old name. When such a file opens,
they move to the new name, so the fire comes back as it was. Saving the file keeps it that way.

What moves: properties whose name starts with "turbo_fire" (settings and custom properties) on scenes, objects and the other data (the settings, the
particle systems, forces, emitter and colour settings, the tags of the live box and of bakes, the snapshot), and the data
the add-on looks up by name (the ramp node group, the render sun). The user's own presets and looks are copied once from
presets/turbo_fire to presets/sloppy_fire."""
import os
import shutil

import bpy
from bpy.app.handlers import persistent

OLD, NEW = "turbo_fire", "sloppy_fire"
NAMES = {"TurboFire Ramps": "SloppyFire Ramps", "TurboFire Sun": "SloppyFire Sun", "TurboFireLive": "SloppyFireLive"}


def _plain(v):
    """An ID property value as plain Python (groups -> dicts, arrays -> lists), ready to be stored under another name"""
    if hasattr(v, "to_dict"):
        return {k: _plain(x) for k, x in v.items()}
    if hasattr(v, "to_list"):
        return v.to_list()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _collections():
    d = bpy.data
    return (d.scenes, d.objects, d.meshes, d.volumes, d.lights, d.materials, d.node_groups, d.worlds, d.curves, d.collections)


def migrate():
    """-> how many things were moved to the new name"""
    n = 0
    for coll in _collections():
        for idb in coll:
            if idb.library is not None:
                continue
            # the add-on's settings (Blender 5: kept apart from the custom properties) and its own custom properties (tags, snapshot)
            stores = [idb]
            sysp = idb.bl_system_properties_get() if hasattr(idb, "bl_system_properties_get") else None
            if sysp is not None:
                stores.append(sysp)
            for st in stores:
                for key in [k for k in st.keys() if k.startswith(OLD)]:
                    try:
                        val = _plain(st[key])
                    except Exception:                        # not something an ID property can hold again: leave it
                        continue
                    st[NEW + key[len(OLD):]] = val           # (replaces the defaults the new name may already have)
                    del st[key]
                    n += 1
            if idb.name in NAMES and coll.get(NAMES[idb.name]) is None:
                idb.name = NAMES[idb.name]
                n += 1
    return n


def copy_user_presets():
    base = os.path.join(bpy.utils.user_resource("SCRIPTS"), "presets")
    old, new = os.path.join(base, OLD), os.path.join(base, NEW)
    if os.path.isdir(old) and not os.path.exists(new):
        shutil.copytree(old, new)                            # (the old folder stays, untouched)


@persistent
def _load_post(_dummy):
    n = migrate()
    if n:
        print(f"Sloppy Fire: moved {n} Turbo Fire settings of this file to the new name (save the file to keep them)")


def _first():
    _load_post(None)                                         # the file that is open while the add-on is enabled
    return None


def register():
    try:
        copy_user_presets()
    except OSError as e:
        print("Sloppy Fire: could not copy the Turbo Fire presets:", e)
    if _load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.insert(0, _load_post)     # before the add-on's own load handler reads the settings
    bpy.app.timers.register(_first, first_interval=0.0)


def unregister():
    if _load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_load_post)
    if bpy.app.timers.is_registered(_first):
        bpy.app.timers.unregister(_first)
