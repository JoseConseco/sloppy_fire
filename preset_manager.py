"""Preset manager: the user's own effect presets and their changed built-ins, kept as files that survive add-on updates.

    <Blender user scripts>/presets/sloppy_fire/
        effects/<Category>/<Preset Name>.json   the settings (+ <Preset Name>.png, the picture in the preset gallery)
        ramps/<Ramp Name>.json                  colour ramp presets (live.py)

A file whose "key" is a built-in preset's key (and in that preset's category) replaces the built-in; Restore Default deletes the file.
Other files add new presets at the end of their category. The built-ins themselves (live_presets.PRESETS as shipped) never change:
a copy is kept here, and PRESETS is rebuilt from it plus the files, so every part of the add-on that reads PRESETS sees the user's
presets with no special case (emitter shape and forces come from the built-in a preset was made from).
"""
import json
import os
import re
import time

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import live, live_presets
from .live_presets import BASE, CATEGORIES, LOOK_BASE, LOOKS, PRESETS

if not hasattr(live_presets, "_BUILTIN"):            # the shipped presets, before any user file touched PRESETS
    live_presets._BUILTIN = dict(PRESETS)
BUILTIN = live_presets._BUILTIN
CAT_NAME = {k: n for k, n, _d in CATEGORIES}
LOOK_KEYS = set(LOOK_BASE) | {k for v in LOOKS.values() for k in v[2]}
INHERIT = ("emitter", "emitter_scale", "forces")    # not settings: taken from the built-in the preset was made from
USER = {}                                            # preset key -> (json path, data) of the user's files
THUMB = 256


def effects_dir(cat, create=True):
    return live.user_dir("effects", live.safe_name(CAT_NAME.get(cat, cat)), create=create)


def preset_keys():
    """Every setting a preset may hold: what BASE, the looks, the particles and any built-in preset set"""
    keys = set(BASE) | set(live.PARTICLE_PROPS) | LOOK_KEYS
    for v in BUILTIN.values():
        keys |= {k for k in v[3] if k not in live.PRESET_SPECIAL}
        keys |= set(v[3].get("after", {}))
    return sorted(keys)


def _plain(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (bool, int, str)):
        return v
    try:
        return [round(x, 6) if isinstance(x, float) else x for x in v]
    except TypeError:
        return None


def _ramp_data(r):
    return ([[round(e.position, 5), [round(c, 5) for c in e.color]] for e in r.elements],
            dict(interpolation=r.interpolation, color_mode=r.color_mode, hue_interpolation=r.hue_interpolation))


def capture(s):
    """The scene's current Sloppy Fire settings as a preset file's content (without name / category / key)"""
    props = s.bl_rna.properties
    sim, look = {}, {}
    for k in preset_keys():
        if k in props:
            v = _plain(getattr(s, k))
            if v is not None:
                (look if k in LOOK_KEYS else sim)[k] = v
    out = dict(settings=sim, look=s.live_look, after=look)
    rn = live._ramp_nodes(s)
    if rn:
        out["ramp"], out["ramp_mode"] = _ramp_data(rn[0])
        out["smoke_ramp"], out["smoke_ramp_mode"] = _ramp_data(rn[1])
    return out


def _entry(data):
    """A user file -> a PRESETS entry (category, name, description, overrides)"""
    base = BUILTIN.get(data.get("based_on")) or BUILTIN.get(data.get("key"))
    over = dict(data.get("settings", {}))
    if data.get("look") in LOOKS:
        over["look"] = data["look"]
    over["after"] = dict(data.get("after", {}))
    for k in ("ramp", "smoke_ramp", "ramp_mode", "smoke_ramp_mode"):
        if data.get(k):
            over[k] = data[k]
    if base:
        for k in INHERIT:
            if k in base[3]:
                over[k] = base[3][k]
    return (data["category"], data.get("name", "Preset"), data.get("description", "") or "Your own preset", over)


def reload():
    """Rebuild PRESETS from the built-ins + the user's files"""
    PRESETS.clear()
    PRESETS.update(BUILTIN)
    USER.clear()
    live.THUMB_PATHS.clear()
    for cat, _n, _d in CATEGORIES:
        folder = effects_dir(cat, create=False)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder), key=str.lower):
            if not f.endswith(".json"):
                continue
            path = os.path.join(folder, f)
            try:
                with open(path) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            data["category"] = cat                       # the folder decides
            data.setdefault("name", f[:-5])
            key = data.get("key")
            if not (key in BUILTIN and BUILTIN[key][0] == cat):
                key = "USER_" + re.sub(r"[^A-Z0-9]+", "_", f"{cat}_{data['name']}".upper()).strip("_")
                while key in PRESETS:
                    key += "_"
            data["key"] = key
            PRESETS[key] = _entry(data)
            USER[key] = (path, data)
            png = path[:-5] + ".png"
            if os.path.isfile(png):
                live.THUMB_PATHS[key] = png
    live._PRESET_ITEMS.clear()


def kind(key):
    """'builtin', 'changed' (the user's version of a built-in) or 'own'"""
    if key in USER:
        return "changed" if key in BUILTIN else "own"
    return "builtin"


def _select(s, key):
    """Show key as the current preset, and the one in use (just saved from the settings), WITHOUT applying it"""
    live.show_preset(s, key)
    s.live_preset_used = key
    live._redraw()


def _write(s, key, name, cat, description=""):
    """Save the current settings as preset key (a built-in's key: the user's version of it); returns the file path"""
    data = capture(s)
    based = key if key in BUILTIN else (USER.get(s.live_preset, (None, {}))[1].get("based_on") or
                                        (s.live_preset if s.live_preset in BUILTIN else None))
    data.update(key=key, name=name, description=description, based_on=based, version=1, saved=time.strftime("%Y-%m-%d %H:%M"))
    old = USER.get(key, (None, None))[0]
    path = old or os.path.join(effects_dir(cat), live.safe_name(name) + ".json")
    live.write_json(path, data)
    reload()
    return path


def _remove_files(path):
    for p in (path, path[:-5] + ".png"):
        if os.path.isfile(p):
            os.remove(p)


# ---------------------------------------------------------------- the picture: drag a square over the viewport
def _shot(path, win, rect):
    """Screenshot of the window, cropped to rect (x0, y0, side: window pixels from the bottom left), saved as a THUMB px PNG"""
    tmp = os.path.join(bpy.app.tempdir or "/tmp", "sloppy_fire_thumb.png")
    with bpy.context.temp_override(window=win, screen=win.screen):
        bpy.ops.screen.screenshot(filepath=tmp, check_existing=False)
    img = bpy.data.images.load(tmp, check_existing=False)
    try:
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        x0, y0, side = rect
        x0, y0 = max(0, min(int(x0), w - 1)), max(0, min(int(y0), h - 1))
        side = max(8, min(int(side), w - x0, h - y0))
        crop = np.ascontiguousarray(px[y0:y0 + side, x0:x0 + side])
        crop[..., 3] = 1.0
        out = bpy.data.images.new("sloppy_fire_thumb", side, side)
        try:
            out.pixels.foreach_set(crop.ravel())
            if side != THUMB:
                out.scale(THUMB, THUMB)
            out.filepath_raw = path
            out.file_format = "PNG"
            out.save()
        finally:
            bpy.data.images.remove(out)
    finally:
        bpy.data.images.remove(img)
        try:
            os.remove(tmp)
        except OSError:
            pass


class SLOPPYFIRE_OT_preset_picture(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_picture"
    bl_label = "Take Preset Picture"
    bl_description = ("Drag a square over the viewport: that part of the screen becomes the preset's picture in the gallery. "
                      "Esc or right click: keep the old picture")
    bl_options = {"REGISTER", "INTERNAL"}
    key: bpy.props.StringProperty(options={"SKIP_SAVE"})
    ask: bpy.props.BoolProperty(options={"SKIP_SAVE"})   # from the popover: a dialog first (it closes the popover, which stays open
    #                                                      over the viewport otherwise and would be in the picture)

    @classmethod
    def poll(cls, context):
        return context.window is not None

    def execute(self, context):                          # the dialog's OK: now the square
        bpy.ops.sloppy_fire.preset_picture("INVOKE_DEFAULT", key=self.key)
        return {"FINISHED"}

    def invoke(self, context, event):
        key = self.key or live.active_settings(context).live_preset
        if key not in USER:
            self.report({"WARNING"}, "Only your own presets (and your versions of built-ins) can get a new picture: save it first")
            return {"CANCELLED"}
        if self.ask:
            self.key = key
            return context.window_manager.invoke_confirm(self, event, title=f"New picture for '{PRESETS[key][1]}'",
                                                         message="Next: drag a square over the viewport", confirm_text="Start")
        self.key, self.start, self.cur = key, None, (event.mouse_x, event.mouse_y)
        self.win = context.window
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self._draw, (), "WINDOW", "POST_PIXEL")
        self.win.cursor_modal_set("CROSSHAIR")
        context.workspace.status_text_set(f"Preset picture for '{PRESETS[key][1]}': drag a square over the effect  |  "
                                          "Esc / right click: keep the old picture")
        context.window_manager.modal_handler_add(self)
        self._redraw()
        return {"RUNNING_MODAL"}

    def _rect(self):
        """(x0, y0, side) of the square from the press point towards the pointer (window pixels)"""
        (ax, ay), (bx, by) = self.start, self.cur
        side = max(abs(bx - ax), abs(by - ay))
        return (ax if bx >= ax else ax - side), (ay if by >= ay else ay - side), side

    def _draw(self):
        region = bpy.context.region
        if self.start is None or region is None:
            if region is not None and self.cur is not None:      # before the press: a cross where the square starts
                x, y = self.cur[0] - region.x, self.cur[1] - region.y
                self._lines([(x - 12, y), (x + 12, y), (x, y - 12), (x, y + 12)], "LINES")
            return
        x0, y0, side = self._rect()
        x0, y0 = x0 - region.x, y0 - region.y
        x1, y1, W, H = x0 + side, y0 + side, region.width, region.height
        shade = [(0, 0, W, y0), (0, y1, W, H), (0, y0, x0, y1), (x1, y0, W, y1)]   # dim everything outside the square
        tris = []
        for a, b, c, d in shade:
            tris += [(a, b), (c, b), (c, d), (a, b), (c, d), (a, d)]
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        sh.uniform_float("color", (0.0, 0.0, 0.0, 0.45))
        batch_for_shader(sh, "TRIS", {"pos": tris}).draw(sh)
        self._lines([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "LINE_LOOP")
        gpu.state.blend_set("NONE")

    @staticmethod
    def _lines(pts, mode):
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.line_width_set(2.0)
        sh.uniform_float("color", (1.0, 0.55, 0.15, 1.0))
        batch_for_shader(sh, mode, {"pos": pts}).draw(sh)
        gpu.state.line_width_set(1.0)

    def _redraw(self):
        for a in self.win.screen.areas:
            a.tag_redraw()

    def _end(self, context):
        bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
        self.win.cursor_modal_restore()
        context.workspace.status_text_set(None)
        self._redraw()

    def modal(self, context, event):
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self.cur = (event.mouse_x, event.mouse_y)
            self._redraw()
            if self.start is None:
                return {"PASS_THROUGH"}                   # the popover it was started from closes when the pointer leaves it
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.start = self.cur = (event.mouse_x, event.mouse_y)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.start is not None:
            rect = self._rect()
            self._end(context)
            if rect[2] < 16:
                self.report({"WARNING"}, "The square was too small: no new picture")
                return {"CANCELLED"}
            path = USER[self.key][0][:-5] + ".png"
            win, key = self.win, self.key

            def later():                                   # after the redraw without the square and the dimming
                try:
                    _shot(path, win, rect)
                    live.THUMB_PATHS[key] = path
                    live._PRESET_ITEMS.clear()
                    live._redraw()
                except Exception as e:                     # noqa: BLE001 - never leave a timer raising
                    print("Sloppy Fire: preset picture failed:", e)
                return None
            bpy.app.timers.register(later, first_interval=0.25)
            return {"FINISHED"}
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._end(context)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}


def _picture(context, key):
    """Start the picture step after a save (the user may skip it with Esc)"""
    try:
        bpy.ops.sloppy_fire.preset_picture("INVOKE_DEFAULT", key=key)
    except RuntimeError:
        pass


# ---------------------------------------------------------------- operators
class SLOPPYFIRE_OT_preset_save_new(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_save_new"
    bl_label = "Save as New Preset"
    bl_description = ("Save the current settings as a new preset, for every file (in your Blender user folder, kept across updates). "
                      "Then drag a square over the viewport for its picture. The name of a built-in preset of that category saves "
                      "your version of the built-in")
    bl_options = {"REGISTER", "INTERNAL"}
    name: bpy.props.StringProperty(name="Name", default="My Preset")
    category: bpy.props.EnumProperty(name="Category", items=CATEGORIES)
    description: bpy.props.StringProperty(name="Description", description="The tooltip in the preset list")
    picture: bpy.props.BoolProperty(name="Take a Picture", default=True,
                                    description="After saving, drag a square over the viewport for the preset's picture")

    def invoke(self, context, event):
        s = live.active_settings(context)
        self.category = s.live_preset_category
        if self.name == "My Preset" and s.live_preset in PRESETS:
            self.name = PRESETS[s.live_preset][1] + " 2"
        return context.window_manager.invoke_props_dialog(self, confirm_text="Save", width=320)

    def execute(self, context):
        s = live.active_settings(context)
        name = self.name.strip()
        if not name:
            return {"CANCELLED"}
        same = [k for k, v in PRESETS.items() if v[0] == self.category and v[1].lower() == name.lower()]
        try:                                               # the same name in that category: that preset is replaced
            _write(s, same[0] if same else "USER_NEW", name, self.category, self.description)
        except OSError as e:
            self.report({"ERROR"}, f"Could not save the preset: {e}")
            return {"CANCELLED"}
        key = next((k for k, (p, d) in USER.items() if d["name"].lower() == name.lower() and d["category"] == self.category), None)
        if key:
            _select(s, key)
            self.report({"INFO"}, f"Saved preset '{name}' in {CAT_NAME[self.category]}")
            if self.picture:
                _picture(context, key)
        return {"FINISHED"}


class SLOPPYFIRE_OT_preset_update(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_update"
    bl_label = "Update Preset"
    bl_description = ("Save the current settings into the current preset, for every file. For a built-in preset this saves your "
                      "version of it (Restore Default brings the original back). Then drag a square for its picture")
    bl_options = {"REGISTER", "INTERNAL"}
    picture: bpy.props.BoolProperty(name="Take a New Picture", default=True,
                                    description="After saving, drag a square over the viewport for the preset's picture")

    @classmethod
    def poll(cls, context):
        return live.used_preset(live.active_settings(context)) in PRESETS

    def invoke(self, context, event):
        name = PRESETS[live.used_preset(live.active_settings(context))][1]
        return context.window_manager.invoke_props_dialog(self, title=f"Update '{name}' with the current settings?",
                                                          confirm_text="Update", width=340)

    def execute(self, context):
        s = live.active_settings(context)
        key = live.used_preset(s)                          # the preset the settings came from, not only the one browsed
        cat, name, desc, _o = PRESETS[key]
        if key in USER:
            desc = USER[key][1].get("description", "")
        try:
            _write(s, key, name, cat, desc)
        except OSError as e:
            self.report({"ERROR"}, f"Could not save the preset: {e}")
            return {"CANCELLED"}
        _select(s, key)
        self.report({"INFO"}, f"Updated preset '{name}'")
        if self.picture:
            _picture(context, key)
        return {"FINISHED"}


class SLOPPYFIRE_OT_preset_delete(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_delete"
    bl_label = "Delete Preset"
    bl_description = "Delete your own preset and its picture (for every file). The current settings stay as they are"
    bl_options = {"REGISTER", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return kind(live.active_settings(context).live_preset) == "own"

    def invoke(self, context, event):
        name = PRESETS[live.active_settings(context).live_preset][1]
        return context.window_manager.invoke_confirm(self, event, title=f"Delete preset '{name}'?", confirm_text="Delete")

    def execute(self, context):
        s = live.active_settings(context)
        key, cat = s.live_preset, PRESETS[s.live_preset][0]
        _remove_files(USER[key][0])
        reload()
        _select(s, next(k for k, v in PRESETS.items() if v[0] == cat))
        return {"FINISHED"}


class SLOPPYFIRE_OT_preset_restore_default(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_restore_default"
    bl_label = "Restore Default"
    bl_description = "Delete your version of this built-in preset (and its picture) and load the original settings"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return kind(live.active_settings(context).live_preset) == "changed"

    def invoke(self, context, event):
        name = PRESETS[live.active_settings(context).live_preset][1]
        return context.window_manager.invoke_confirm(self, event, title=f"Restore the original '{name}'?",
                                                     message="Your version of it is deleted", confirm_text="Restore")

    def execute(self, context):
        s = live.active_settings(context)
        key = s.live_preset
        _remove_files(USER[key][0])
        reload()
        if live.used_preset(s) == key:                     # in use: the original's settings
            live.apply_preset(s, key)
        return {"FINISHED"}


class SLOPPYFIRE_OT_preset_restore_all(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_restore_all"
    bl_label = "Restore All Defaults"
    bl_description = "Delete your versions of all built-in presets (your own new presets stay)"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return any(k in BUILTIN for k in USER)

    def invoke(self, context, event):
        n = sum(k in BUILTIN for k in USER)
        return context.window_manager.invoke_confirm(self, event, title=f"Restore {n} built-in preset{'s' * (n != 1)}?",
                                                     message="Your versions of them are deleted. Your own presets stay",
                                                     confirm_text="Restore All")

    def execute(self, context):
        s = live.active_settings(context)
        cur = s.live_preset
        changed = cur in USER and cur in BUILTIN
        for k in [k for k in USER if k in BUILTIN]:
            _remove_files(USER[k][0])
        reload()
        if changed and live.used_preset(s) == cur:
            live.apply_preset(s, cur)
        return {"FINISHED"}


class SLOPPYFIRE_OT_preset_folder(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_folder"
    bl_label = "Open Presets Folder"
    bl_description = "Open the folder with your presets (copy files from here to share them; Reload after adding some)"
    bl_options = {"REGISTER", "INTERNAL"}

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=live.user_dir())
        return {"FINISHED"}


class SLOPPYFIRE_OT_preset_reload(bpy.types.Operator):
    bl_idname = "sloppy_fire.preset_reload"
    bl_label = "Reload Presets"
    bl_description = "Read the presets folder again (after copying preset files into it)"
    bl_options = {"REGISTER", "INTERNAL"}

    def execute(self, context):
        reload()
        live._redraw()
        return {"FINISHED"}


class SLOPPYFIRE_PT_preset_manager(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"          # only shown as a popover (next to the Preset list)
    bl_label = "Manage Presets"

    def draw(self, context):
        s = live.active_settings(context)
        key = live.used_preset(s)
        lay = self.layout
        lay.ui_units_x = 13
        name = PRESETS[key][1] if key in PRESETS else "?"
        k = kind(key)
        col = lay.column(align=True)
        col.label(text=name, icon="PRESET")
        col.label(text={"builtin": "Built-in preset", "changed": "Your version of a built-in preset",
                        "own": "Your own preset"}[k], icon={"builtin": "BLANK1", "changed": "MODIFIER", "own": "USER"}[k])
        lay.separator()
        col = lay.column(align=True)
        col.operator(SLOPPYFIRE_OT_preset_update.bl_idname, text=f'Update "{name}"', icon="FILE_REFRESH")
        col.operator(SLOPPYFIRE_OT_preset_save_new.bl_idname, text="Save as New...", icon="ADD")
        row = col.row(align=True)
        row.enabled = k != "builtin"
        op = row.operator(SLOPPYFIRE_OT_preset_picture.bl_idname, text="New Picture", icon="IMAGE_DATA")
        op.key, op.ask = key, True
        if k == "changed":
            col.operator(SLOPPYFIRE_OT_preset_restore_default.bl_idname, icon="LOOP_BACK")
        elif k == "own":
            col.operator(SLOPPYFIRE_OT_preset_delete.bl_idname, text="Delete", icon="TRASH")
        lay.separator()
        col = lay.column(align=True)
        n = sum(k in BUILTIN for k in USER)
        col.operator(SLOPPYFIRE_OT_preset_restore_all.bl_idname, text=f"Restore All Defaults ({n})", icon="LOOP_BACK")
        row = col.row(align=True)
        row.operator(SLOPPYFIRE_OT_preset_folder.bl_idname, text="Folder", icon="FILE_FOLDER")
        row.operator(SLOPPYFIRE_OT_preset_reload.bl_idname, text="Reload", icon="FILE_REFRESH")


# ---------------------------------------------------------------- snapshot: a quick A / B of the settings, kept in the scene
SNAP = "sloppy_fire_snapshot"           # id-property of the active fire (the scene while there is none): the other version's settings (JSON)
SNAP_SHOWN = "sloppy_fire_snapshot_shown"   # True while the snapshot is what the panels show (yours waits in SNAP)


def _snap_data(s):
    data = capture(s)
    data["used"] = s.live_preset_used
    return data


def _snap_restore(s, data):
    """Put captured settings back on the running fire (no restart, like moving the sliders)"""
    props = s.bl_rna.properties
    room = (s.live_width, s.live_height)
    vals = {**data.get("settings", {}), **data.get("after", {})}
    order = sorted(vals, key=lambda k: k != "live_particles")      # the particle kind first: it sets the particle settings
    for k in order:
        if k in props and _plain(getattr(s, k)) != vals[k]:
            try:
                setattr(s, k, vals[k])
            except (AttributeError, TypeError, ValueError):
                pass
    if data.get("look") in LOOKS:
        s["live_look"] = list(LOOKS).index(data["look"])           # shown as picked, its settings are already in vals
    for i, k in enumerate(("ramp", "smoke_ramp")):
        if data.get(k):
            live._ramps(s, create=True)
            r = live._ramp_nodes(s)[i]
            live._set_ramp(r, [(float(p), tuple(float(c) for c in col)) for p, col in data[k]])
            for a, v in (data.get(k + "_mode") or {}).items():
                try:
                    setattr(r, a, v)
                except (TypeError, ValueError):
                    pass
    s.live_preset_used = data.get("used", "")
    if (s.live_width, s.live_height) != room and any(
            (o := bpy.data.objects.get(n)) is not None and not o.get(live.LIVE_TAG + "_manual_box") for n in live.SIMS):
        live._restart_all(s)                                       # the room around the emitters sizes the box
    live._redraw()


class SLOPPYFIRE_OT_snapshot_save(bpy.types.Operator):
    bl_idname = "sloppy_fire.snapshot_save"
    bl_label = "Save Snapshot"
    bl_description = ("Keep the current settings as a snapshot (in this .blend), then go on changing them. Compare switches "
                      "between your settings and the snapshot")
    bl_options = {"REGISTER", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        if live.active_settings(context).id_data.get(SNAP_SHOWN):
            cls.poll_message_set("The snapshot is shown now: click Compare to get your settings back first")
            return False
        return True

    def execute(self, context):
        s = live.active_settings(context)
        s.id_data[SNAP] = json.dumps(_snap_data(s))
        s.id_data[SNAP_SHOWN] = False
        self.report({"INFO"}, "Snapshot saved")
        return {"FINISHED"}


class SLOPPYFIRE_OT_snapshot_swap(bpy.types.Operator):
    bl_idname = "sloppy_fire.snapshot_swap"
    bl_label = "Compare With Snapshot"
    bl_description = "Switch between your settings and the snapshot (click again to switch back). The fire goes on burning"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return bool(live.active_settings(context).id_data.get(SNAP))

    def execute(self, context):
        s = live.active_settings(context)
        sc = s.id_data
        try:
            other = json.loads(sc[SNAP])
        except (ValueError, TypeError):
            return {"CANCELLED"}
        sc[SNAP] = json.dumps(_snap_data(s))
        _snap_restore(s, other)
        sc[SNAP_SHOWN] = not sc.get(SNAP_SHOWN, False)
        return {"FINISHED"}


class SLOPPYFIRE_OT_snapshot_clear(bpy.types.Operator):
    bl_idname = "sloppy_fire.snapshot_clear"
    bl_label = "Delete Snapshot"
    bl_description = "Forget the snapshot. The settings shown now stay"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return bool(live.active_settings(context).id_data.get(SNAP))

    def execute(self, context):
        for k in (SNAP, SNAP_SHOWN):
            owner = live.active_settings(context).id_data
            if k in owner:
                del owner[k]
        return {"FINISHED"}


def draw_snapshot(layout, context):
    """The snapshot row of the Live GPU Fire panel (the snapshot belongs to the active fire)"""
    sc = live.active_settings(context).id_data
    row = layout.row(align=True)
    if not sc.get(SNAP):
        row.operator(SLOPPYFIRE_OT_snapshot_save.bl_idname, text="Save Snapshot", icon="IMAGE_REFERENCE")
        return
    shown = bool(sc.get(SNAP_SHOWN))
    row.operator(SLOPPYFIRE_OT_snapshot_save.bl_idname, text="", icon="IMAGE_REFERENCE")
    sub = row.row(align=True)
    sub.alert = shown
    sub.operator(SLOPPYFIRE_OT_snapshot_swap.bl_idname, text="Showing: Snapshot" if shown else "Showing: Yours", icon="ARROW_LEFTRIGHT")
    row.operator(SLOPPYFIRE_OT_snapshot_clear.bl_idname, text="", icon="X")


classes = (SLOPPYFIRE_OT_snapshot_save, SLOPPYFIRE_OT_snapshot_swap, SLOPPYFIRE_OT_snapshot_clear, SLOPPYFIRE_OT_preset_picture, SLOPPYFIRE_OT_preset_save_new, SLOPPYFIRE_OT_preset_update, SLOPPYFIRE_OT_preset_delete,
           SLOPPYFIRE_OT_preset_restore_default, SLOPPYFIRE_OT_preset_restore_all, SLOPPYFIRE_OT_preset_folder, SLOPPYFIRE_OT_preset_reload,
           SLOPPYFIRE_PT_preset_manager)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    reload()


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    PRESETS.clear()
    PRESETS.update(BUILTIN)
    USER.clear()
    live.THUMB_PATHS.clear()
