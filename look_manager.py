"""Look presets of the user: save the Look panel's settings (lighting, colours, both colour ramps) as a look of its own, or as their
version of a built-in look, kept as files next to the effect presets:

    <Blender user scripts>/presets/sloppy_fire/looks/<Look Name>.json

Like the effect presets (preset_manager.py): a file whose "key" is a built-in look's key replaces it (Restore Default deletes the
file), other files add looks after the built-in ones. The shipped looks are kept in live_presets._BUILTIN_LOOKS and LOOKS is
rebuilt from them plus the files, so everything that reads LOOKS (the Look buttons, presets, Compare / Mix) sees the user's looks.
"""
import json
import os
import re

import bpy

from . import live, preset_manager
from .live_presets import BUILTIN_LOOKS as BUILTIN, LOOKS
USER = {}                                             # look key -> (json path, data) of the user's files


def looks_dir(create=True):
    return live.user_dir("looks", create=create)


def capture(s):
    """The Look panel's settings now: {settings, ramp, smoke_ramp}"""
    props = s.bl_rna.properties
    vals = {k: preset_manager._plain(getattr(s, k)) for k in sorted(preset_manager.LOOK_KEYS) if k in props}
    out = dict(settings={k: v for k, v in vals.items() if v is not None})
    rn = live._ramp_nodes(s)
    if rn:
        out["ramp"] = preset_manager._ramp_data(rn[0])[0]
        out["smoke_ramp"] = preset_manager._ramp_data(rn[1])[0]
    return out


def reload():
    """Rebuild LOOKS from the built-ins + the user's files"""
    LOOKS.clear()
    LOOKS.update(BUILTIN)
    USER.clear()
    folder = looks_dir(create=False)
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder), key=str.lower):
            if not f.endswith(".json"):
                continue
            path = os.path.join(folder, f)
            try:
                with open(path) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not isinstance(data.get("settings"), dict):
                continue
            data.setdefault("name", f[:-5])
            key = data.get("key")
            if key not in BUILTIN:
                key = "USER_" + re.sub(r"[^A-Z0-9]+", "_", data["name"].upper()).strip("_")
                while key in LOOKS:
                    key += "_"
            data["key"] = key
            LOOKS[key] = (data["name"], data.get("description", "") or "Your own look", dict(data["settings"]),
                          data.get("ramp") or None, data.get("smoke_ramp") or None)
            USER[key] = (path, data)
    live._LOOK_ITEMS.clear()
    live._redraw()


def kind(key):
    """'builtin', 'changed' (the user's version of a built-in) or 'own'"""
    if key in USER:
        return "changed" if key in BUILTIN else "own"
    return "builtin"


def _show(s, key):
    """Show key as the picked look WITHOUT applying it again (the settings are already the look's)"""
    if key in LOOKS:
        s["live_look"] = list(LOOKS).index(key)
    live._redraw()


def _write(s, key, name, description=""):
    folder = looks_dir()
    path = USER[key][0] if key in USER else os.path.join(folder, live.safe_name(name) + ".json")
    data = dict(key=key, name=name, description=description, **capture(s))
    live.write_json(path, data)
    return path


def _remove(key):
    try:
        os.remove(USER[key][0])
    except (OSError, KeyError):
        pass


class SLOPPYFIRE_OT_look_save_new(bpy.types.Operator):
    bl_idname = "sloppy_fire.look_save_new"
    bl_label = "Save Look as New"
    bl_description = "Save the Look panel's settings (lighting, colours and both colour ramps) as a new look"
    bl_options = {"REGISTER", "INTERNAL"}
    name: bpy.props.StringProperty(name="Name", default="My Look")
    description: bpy.props.StringProperty(name="Tooltip", default="")

    def invoke(self, context, event):
        s = live.active_settings(context)
        if self.name == "My Look" and s.live_look in LOOKS:
            self.name = LOOKS[s.live_look][0] + " 2"
        return context.window_manager.invoke_props_dialog(self, title="Save Look as New", confirm_text="Save", width=320)

    def execute(self, context):
        s = live.active_settings(context)
        name = self.name.strip() or "My Look"
        same = next((k for k, (_p, d) in USER.items() if k not in BUILTIN and d.get("name", "").lower() == name.lower()), None)
        try:
            path = _write(s, same or "", name, self.description)       # a new name: reload() gives it a USER_ key
        except OSError as e:
            self.report({"ERROR"}, f"Could not save the look: {e}")
            return {"CANCELLED"}
        reload()
        key = next((k for k, (p, _d) in USER.items() if p == path), None)
        if key:
            _show(s, key)
        self.report({"INFO"}, f"Saved look '{name}'")
        return {"FINISHED"}


class SLOPPYFIRE_OT_look_update(bpy.types.Operator):
    bl_idname = "sloppy_fire.look_update"
    bl_label = "Update Look"
    bl_description = ("Save the Look panel's settings into the picked look. For a built-in look this saves your version of it "
                      "(Restore Default brings the original back)")
    bl_options = {"REGISTER", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return live.active_settings(context).live_look in LOOKS

    def invoke(self, context, event):
        name = LOOKS[live.active_settings(context).live_look][0]
        return context.window_manager.invoke_confirm(self, event, title=f"Update the look '{name}'?",
                                                     message="With the Look panel's settings as they are now", confirm_text="Update")

    def execute(self, context):
        s = live.active_settings(context)
        key = s.live_look
        name, desc = LOOKS[key][0], (USER[key][1].get("description", "") if key in USER else LOOKS[key][1])
        try:
            _write(s, key, name, desc)
        except OSError as e:
            self.report({"ERROR"}, f"Could not save the look: {e}")
            return {"CANCELLED"}
        reload()
        _show(s, key)
        self.report({"INFO"}, f"Updated look '{name}'")
        return {"FINISHED"}


class SLOPPYFIRE_OT_look_delete(bpy.types.Operator):
    bl_idname = "sloppy_fire.look_delete"
    bl_label = "Delete Look"
    bl_description = "Delete your own look (the settings stay as they are)"
    bl_options = {"REGISTER", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return kind(live.active_settings(context).live_look) == "own"

    def invoke(self, context, event):
        name = LOOKS[live.active_settings(context).live_look][0]
        return context.window_manager.invoke_confirm(self, event, title=f"Delete the look '{name}'?", confirm_text="Delete")

    def execute(self, context):
        s = live.active_settings(context)
        _remove(s.live_look)
        reload()
        _show(s, "DEFAULT")
        return {"FINISHED"}


class SLOPPYFIRE_OT_look_restore_default(bpy.types.Operator):
    bl_idname = "sloppy_fire.look_restore_default"
    bl_label = "Restore Default"
    bl_description = "Delete your version of this built-in look and use the original"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return kind(live.active_settings(context).live_look) == "changed"

    def execute(self, context):
        s = live.active_settings(context)
        key = s.live_look
        _remove(key)
        reload()
        live._apply_look(s, key)
        _show(s, key)
        return {"FINISHED"}


class SLOPPYFIRE_OT_look_restore_all(bpy.types.Operator):
    bl_idname = "sloppy_fire.look_restore_all"
    bl_label = "Restore All Default Looks"
    bl_description = "Delete your versions of all built-in looks (your own new looks stay)"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return any(k in BUILTIN for k in USER)

    def invoke(self, context, event):
        n = sum(k in BUILTIN for k in USER)
        return context.window_manager.invoke_confirm(self, event, title=f"Restore {n} built-in look{'s' * (n != 1)}?",
                                                     message="Your versions of them are deleted. Your own looks stay", confirm_text="Restore All")

    def execute(self, context):
        s = live.active_settings(context)
        cur = s.live_look
        changed = cur in USER and cur in BUILTIN
        for k in [k for k in USER if k in BUILTIN]:
            _remove(k)
        reload()
        if changed:
            live._apply_look(s, cur)
            _show(s, cur)
        return {"FINISHED"}


class SLOPPYFIRE_PT_look_manager(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"          # only shown as a popover (next to the Look buttons)
    bl_label = "Manage Looks"

    def draw(self, context):
        s = live.active_settings(context)
        key = s.live_look
        lay = self.layout
        lay.ui_units_x = 12
        name = LOOKS[key][0] if key in LOOKS else "?"
        k = kind(key)
        col = lay.column(align=True)
        col.label(text=name, icon="SHADING_RENDERED")
        col.label(text={"builtin": "Built-in look", "changed": "Your version of a built-in look", "own": "Your own look"}[k])
        lay.separator()
        col = lay.column(align=True)
        col.operator(SLOPPYFIRE_OT_look_update.bl_idname, text=f'Update "{name}"', icon="FILE_REFRESH")
        col.operator(SLOPPYFIRE_OT_look_save_new.bl_idname, text="Save as New...", icon="ADD")
        if k == "changed":
            col.operator(SLOPPYFIRE_OT_look_restore_default.bl_idname, icon="LOOP_BACK")
        elif k == "own":
            col.operator(SLOPPYFIRE_OT_look_delete.bl_idname, text="Delete", icon="TRASH")
        lay.separator()
        col = lay.column(align=True)
        n = sum(k in BUILTIN for k in USER)
        col.operator(SLOPPYFIRE_OT_look_restore_all.bl_idname, text=f"Restore All Defaults ({n})", icon="LOOP_BACK")
        row = col.row(align=True)
        row.operator("sloppy_fire.preset_folder", text="Folder", icon="FILE_FOLDER")
        row.operator(SLOPPYFIRE_OT_look_reload.bl_idname, text="Reload", icon="FILE_REFRESH")


class SLOPPYFIRE_OT_look_reload(bpy.types.Operator):
    bl_idname = "sloppy_fire.look_reload"
    bl_label = "Reload Looks"
    bl_description = "Read the looks folder again (after copying look files into it)"
    bl_options = {"REGISTER", "INTERNAL"}

    def execute(self, context):
        reload()
        return {"FINISHED"}


classes = (SLOPPYFIRE_OT_look_save_new, SLOPPYFIRE_OT_look_update, SLOPPYFIRE_OT_look_delete, SLOPPYFIRE_OT_look_restore_default,
           SLOPPYFIRE_OT_look_restore_all, SLOPPYFIRE_OT_look_reload, SLOPPYFIRE_PT_look_manager)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    reload()


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    LOOKS.clear()
    LOOKS.update(BUILTIN)
    USER.clear()
    live._LOOK_ITEMS.clear()
