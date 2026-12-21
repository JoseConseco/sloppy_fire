"""Sloppy Fire settings: each fire's own (object.sloppy_fire, on the fire's box) and the scene's (scene.sloppy_fire: what the
panels show while there is no fire, the settings about the whole scene, and the sprite export)."""

import bpy

from .live import LIVE_PROPS
from .sprites import SPRITE_PROPS


class SLOPPYFIRE_PG_settings(bpy.types.PropertyGroup):
    pass


SLOPPYFIRE_PG_settings.__annotations__ = {**LIVE_PROPS, **SPRITE_PROPS}


def register():
    bpy.utils.register_class(SLOPPYFIRE_PG_settings)
    bpy.types.Scene.sloppy_fire = bpy.props.PointerProperty(type=SLOPPYFIRE_PG_settings)
    bpy.types.Object.sloppy_fire = bpy.props.PointerProperty(type=SLOPPYFIRE_PG_settings)   # each fire's own settings


def unregister():
    del bpy.types.Object.sloppy_fire
    del bpy.types.Scene.sloppy_fire
    bpy.utils.unregister_class(SLOPPYFIRE_PG_settings)
