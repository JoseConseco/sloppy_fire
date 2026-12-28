"""Compare / Mix: what differs between the scene's settings and a preset, in groups, and a live blend of the two.

A dialog (opened from the button next to the Preset list). It lists only the settings that differ, grouped like the panels
(Emission, Combustion, Motion, ..., Look, Particles). Every group has a checkbox and its own Mix slider. Ticking a group moves it
towards the preset AT ONCE, in the running fire: numbers and colours blend by the Mix, switches, choices and colour ramps change
from 50% on. Untick it and the group is as it was. OK keeps what you see, Cancel puts every setting back.
The settings as they were when the dialog opened are kept in ORIG; every change is worked out from them, never from the blend
on screen, so the sliders can go back and forth. The arrow on a row takes that one value from the preset for good.
"""
import bpy

from . import live, preset_manager
from .live_presets import BASE, LOOK_BASE, LOOKS, PRESETS

# (id, label, settings): the Simulation panel's groups, then what they leave out, the look and the particles
SIM_GROUPS = [(pid[7:].upper(), label, ((head,) if head else ()) + tuple(props)) for pid, label, _c, head, props in live.SLOPPYFIRE_PT_live_sim.GROUPS]
GROUPS = [(g, label) for g, label, _p in SIM_GROUPS] + [("OTHER", "Wind and Other"), ("LOOK", "Look"), ("FILTERS", "Filters"), ("PARTICLES", "Particles")]
GROUP_OF = {k: g for g, _l, props in SIM_GROUPS for k in props}
SKIP = {"live_resolution", "live_fine_smoke", "live_fire_size_lock", "live_fire_size", "live_follow", "live_follow_object", "live_fit_path"}   # the scene's, not a preset's
LOOK_EXTRA = {"live_brightness", "live_smoke_density", "live_flame_color", "live_smoke_color"}   # in the Look panel, set by the preset itself
RAMPS = (("ramp", "Flame Ramp", 0), ("smoke_ramp", "Smoke Ramp", 1))


def group_of(key):
    if key in live.FILTER_PROPS:
        return "FILTERS"
    if key in preset_manager.LOOK_KEYS or key in LOOK_EXTRA:
        return "LOOK"
    if key in live.PARTICLE_PROPS:
        return "PARTICLES"
    return GROUP_OF.get(key, "OTHER")


def preset_values(key):
    """Every setting the preset would set -> (values, {"ramp": stops or None, "smoke_ramp": ...}, look)"""
    over = PRESETS[key][3]
    look = live._preset_look(key)
    vals = {**BASE, **{k: v for k, v in over.items() if k not in live.PRESET_SPECIAL},
            **LOOK_BASE, **LOOKS[look][2], **over.get("after", {})}
    vals.pop("live_seed", None)                              # a seed is not an amount: nothing to mix
    ramps = {"ramp": over.get("ramp") or LOOKS[look][3], "smoke_ramp": over.get("smoke_ramp") or LOOKS[look][4]}
    return vals, ramps, look


def _same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= 1e-4 * max(1.0, abs(a), abs(b))


def _stops(ramp):
    return [(round(e.position, 4), tuple(round(c, 4) for c in e.color)) for e in ramp.elements]


def _fmt(s, key, v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "On" if v else "Off"
    if isinstance(v, str):
        p = s.bl_rna.properties[key]
        return next((i.name for i in p.enum_items if i.identifier == v), v) if p.type == "ENUM" else v
    if key in ("ramp", "smoke_ramp"):
        return "%d stops" % len(v)
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join("%.2g" % x for x in v[:4]) + ")"
    return ("%.3g" % v) if isinstance(v, float) else str(v)


def _blend(cur, new, f):
    if isinstance(cur, (bool, str)) or isinstance(new, (bool, str)):
        return new if f >= 0.5 else cur
    if isinstance(cur, (list, tuple)):
        return [_blend(a, b, f) for a, b in zip(cur, new)]
    v = cur + (new - cur) * f
    return int(round(v)) if isinstance(cur, int) and isinstance(new, int) else v


def snapshot(s):
    """The scene's settings now: {setting: value}, the two ramps' stops (or None), the picked look"""
    cap = preset_manager.capture(s)
    rn = live._ramp_nodes(s)
    return dict(vals={**cap["settings"], **cap["after"]}, ramps=[_stops(r) for r in rn] if rn else None, look=s.get("live_look"))


ORIG = {}                # the snapshot while the dialog is open (empty: closed)
EXCLUDED = set()         # settings unticked in the dialog: they stay the user's


def differences(s, key):
    """-> {group: [(setting, yours, preset's)]}, ramps as ("ramp" | "smoke_ramp", None, stops). "Yours" = as the dialog opened"""
    vals, ramps, _look = preset_values(key)
    base = ORIG or snapshot(s)
    out = {}
    for k, v in vals.items():
        cur, v = base["vals"].get(k), preset_manager._plain(v)
        if k in SKIP or cur is None or v is None or _same(cur, v):
            continue
        out.setdefault(group_of(k), []).append((k, cur, v))
    for rk, _label, i in RAMPS:
        stops = ramps[rk]
        if stops and (base["ramps"] is None or not _same([list(c) + [p] for p, c in base["ramps"][i]],
                                                         [list(c) + [float(p)] for p, c in stops])):
            out.setdefault("LOOK", []).append((rk, None, stops))
    return out


def _set(s, k, v):
    if not _same(preset_manager._plain(getattr(s, k)), v):
        try:
            setattr(s, k, v)
        except (AttributeError, TypeError, ValueError):
            pass


def preview(self=None, context=None):
    """Every setting = its value when the dialog opened, moved towards the preset by its group's Mix (ticked groups only)"""
    context = context or bpy.context
    s, m, key = live.active_settings(context), context.window_manager.sloppy_fire_mix, _target(context)
    if not ORIG or key is None:
        return
    vals, ramps, look = preset_values(key)
    props = s.bl_rna.properties
    amount = {g: (getattr(m, "mix_" + g) if getattr(m, "on_" + g) else 0.0) for g, _l in GROUPS}
    room = (s.live_width, s.live_height)
    for k, o in ORIG["vals"].items():
        if k not in props:
            continue
        new = preset_manager._plain(vals[k]) if k in vals and k not in SKIP and k not in EXCLUDED else None
        _set(s, k, o if new is None else _blend(o, new, amount[group_of(k)]))
    take = amount["LOOK"] >= 0.5
    for rk, _label, i in RAMPS:
        want = [(float(p), tuple(float(c) for c in col)) for p, col in ramps[rk]] if take and ramps[rk] and rk not in EXCLUDED else (ORIG["ramps"] or [None, None])[i]
        if want:
            live._ramps(s, create=True)
            r = live._ramp_nodes(s)[i]
            if not _same([list(c) + [p] for p, c in _stops(r)], [list(c) + [p] for p, c in want]):
                live._set_ramp(r, want)
    if take:
        s["live_look"] = list(LOOKS).index(look)
    elif ORIG["look"] is not None:
        s["live_look"] = ORIG["look"]
    if (s.live_width, s.live_height) != room and any(
            (o := bpy.data.objects.get(n)) is not None and not o.get(live.LIVE_TAG + "_manual_box") for n in live.SIMS):
        live._restart_all(s)            # the room around the emitters sizes the box: only a restart (with a new box) shows it
    live._redraw()


def _target(context):
    """The preset picked in the panel's list (picking it does not apply it)"""
    key = live.active_settings(context).live_preset
    return key if key in PRESETS else None


def _set_all(self, context):
    for g, _l in GROUPS:
        self["mix_" + g] = self.mix_all
    preview(self, context)


class SloppyFireMix(bpy.types.PropertyGroup):
    mix_all: bpy.props.FloatProperty(name="Mix All", default=1.0, min=0.0, max=1.0, subtype="FACTOR", update=_set_all,
                                     description="Sets the Mix of every group")


for _g, _label in GROUPS:
    SloppyFireMix.__annotations__["on_" + _g] = bpy.props.BoolProperty(
        name=_label, default=False, update=preview,
        description="Take this group (%s) from the preset, by its Mix. The fire shows it at once; untick to put the group back" % _label)
    SloppyFireMix.__annotations__["mix_" + _g] = bpy.props.FloatProperty(
        name="Mix", default=1.0, min=0.0, max=1.0, subtype="FACTOR", update=preview,
        description="How far this group goes towards the preset. Numbers and colours blend; switches, choices and "
                    "colour ramps change from 50% on")
    SloppyFireMix.__annotations__["open_" + _g] = bpy.props.BoolProperty(name="Show", default=False, description="Show the settings that differ")


class SLOPPYFIRE_OT_preset_mix(bpy.types.Operator):
    bl_idname = "sloppyfire.preset_mix_open"
    bl_label = "Compare / Mix With Preset"
    bl_description = ("See which settings differ from the preset picked in the list, in groups, and mix parts of it into your "
                      "settings (only its look, say). The fire shows every change at once. OK keeps it, Cancel puts your settings back")
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        s, m = live.active_settings(context), context.window_manager.sloppy_fire_mix
        ORIG.clear()                                     # (no preview while the dialog is set up)
        EXCLUDED.clear()
        for g, _l in GROUPS:
            m["on_" + g] = False
        if _target(context) is None:
            self.report({"WARNING"}, "Pick a preset in the list first")
            return {"CANCELLED"}
        ORIG.update(snapshot(s))
        ORIG["sims"] = {}                                # the running fires as they are now: Cancel puts them back too
        for name, sim in live.SIMS.items():
            try:
                ORIG["sims"][name] = (sim, sim.save_state())
            except Exception:                            # (no GPU state yet)
                pass
        return context.window_manager.invoke_props_dialog(self, width=400)

    def execute(self, context):                          # OK: what the fire shows stays
        ORIG.clear()
        return {"FINISHED"}

    def cancel(self, context):                           # Esc, or a click outside: as it was
        m = context.window_manager.sloppy_fire_mix
        for g, _l in GROUPS:
            m["on_" + g] = False
        preview(context=context)
        for name, (_old, state) in ORIG.get("sims", {}).items():
            sim = live.SIMS.get(name)                    # (a new sim after a restart: the same grid, so the state fits)
            if sim is not None:
                try:
                    sim.load_state(*state)
                except ValueError:                       # the grid changed meanwhile: it goes on from its new start
                    pass
        ORIG.clear()
        live._redraw()

    def draw(self, context):
        s, m = live.active_settings(context), context.window_manager.sloppy_fire_mix
        lay = self.layout
        key = _target(context)
        if key is None:
            return
        lay.label(text="With: " + PRESETS[key][1] + ("   (the preset in use)" if key == live.used_preset(s) else ""),
                  icon_value=live._thumb(key))
        dom = live.find_live_domain(context)
        if dom is not None:                              # the fire shows the mix at once: run it from here (the panel's Play closes the dialog)
            playing = dom.name in live._PLAYING
            row = lay.row(align=True)
            row.operator(live.SLOPPYFIRE_OT_live_play.bl_idname, text="Pause" if playing else "Play Preview",
                         icon="PAUSE" if playing else "PLAY")
            row.operator(live.SLOPPYFIRE_OT_live_step.bl_idname, text="", icon="FRAME_NEXT")
            row.operator(live.SLOPPYFIRE_OT_live_reset.bl_idname, icon="FILE_REFRESH")
        diff = differences(s, key)
        if not diff:
            lay.label(text="Your settings are the same as this preset", icon="CHECKMARK")
            return
        lay.prop(m, "mix_all", slider=True)
        props = s.bl_rna.properties
        names = dict((rk, rl) for rk, rl, _i in RAMPS)
        col = lay.column(align=True)
        for g, label in GROUPS:
            rows = diff.get(g)
            if not rows:
                continue
            is_open, on = getattr(m, "open_" + g), getattr(m, "on_" + g)
            head = col.row(align=True)
            head.prop(m, "open_" + g, text="", emboss=False, icon="DOWNARROW_HLT" if is_open else "RIGHTARROW")
            off = sum(k in EXCLUDED for k, _c, _n in rows)
            head.prop(m, "on_" + g, text="%s (%d%s)" % (label, len(rows), ", %d off" % off if off else ""))
            sub = head.row(align=True)
            sub.active = on
            sub.prop(m, "mix_" + g, text="", slider=True)
            if not is_open:
                continue
            box = col.box().column(align=True)
            for k, cur, new in rows:
                r = box.row(align=True)
                skip = k in EXCLUDED
                sp = r.row(align=True)
                sp.active = not skip
                sp = sp.split(factor=0.42, align=True)
                sp.label(text=names.get(k) or props[k].name)
                sp2 = sp.split(factor=0.5, align=True)
                sp2.label(text=_fmt(s, k, cur) if cur is not None else "yours")
                sp2.label(text=_fmt(s, k, new), icon="FORWARD")
                r.operator(SLOPPYFIRE_OT_preset_mix_skip.bl_idname, text="", icon="CHECKBOX_DEHLT" if skip else "CHECKBOX_HLT",
                           emboss=False).key = k


class SLOPPYFIRE_OT_preset_mix_skip(bpy.types.Operator):
    bl_idname = "sloppyfire.preset_mix_skip"
    bl_label = "Use This Setting"
    bl_description = ("Ticked: the setting comes from the preset with its group. Unticked: yours stays, whatever the group does "
                      "(e.g. take Motion without the preset's Buoyancy)")
    bl_options = {"INTERNAL"}

    key: bpy.props.StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    def execute(self, context):
        if not ORIG:
            return {"CANCELLED"}
        EXCLUDED.symmetric_difference_update({self.key})
        preview(context=context)
        return {"FINISHED"}


classes = (SloppyFireMix, SLOPPYFIRE_OT_preset_mix_skip, SLOPPYFIRE_OT_preset_mix)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.sloppy_fire_mix = bpy.props.PointerProperty(type=SloppyFireMix)


def unregister():
    del bpy.types.WindowManager.sloppy_fire_mix
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    ORIG.clear()
