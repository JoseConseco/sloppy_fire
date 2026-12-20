"""The scene's Sloppy Fire settings (scene.sloppy_fire): the live GPU fire and the sprite export."""

import bpy

from .live import LIVE_PROPS
from .sprites import SPRITE_PROPS


class SLOPPYFIRE_PG_settings(bpy.types.PropertyGroup):
    pass


SLOPPYFIRE_PG_settings.__annotations__ = {**LIVE_PROPS, **SPRITE_PROPS}


def register():
    bpy.utils.register_class(SLOPPYFIRE_PG_settings)
    bpy.types.Scene.sloppy_fire = bpy.props.PointerProperty(type=SLOPPYFIRE_PG_settings)


def unregister():
    del bpy.types.Scene.sloppy_fire
    bpy.utils.unregister_class(SLOPPYFIRE_PG_settings)
