"""The scene's Turbo Fire settings (scene.turbo_fire): the live GPU fire and the sprite export."""

import bpy

from .live import LIVE_PROPS
from .sprites import SPRITE_PROPS


class TURBOFIRE_PG_settings(bpy.types.PropertyGroup):
    pass


TURBOFIRE_PG_settings.__annotations__ = {**LIVE_PROPS, **SPRITE_PROPS}


def register():
    bpy.utils.register_class(TURBOFIRE_PG_settings)
    bpy.types.Scene.turbo_fire = bpy.props.PointerProperty(type=TURBOFIRE_PG_settings)


def unregister():
    del bpy.types.Scene.turbo_fire
    bpy.utils.unregister_class(TURBOFIRE_PG_settings)
