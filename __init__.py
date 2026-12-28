#  Sloppy Fire - live GPU fire, smoke and explosions in the viewport
#  (c) 2026 Slop Forge contributors (made with AI)
#
# ##### BEGIN GPL LICENSE BLOCK #####
#  This program is free software; you can redistribute it and/or modify it under the terms of the GNU General Public
#  License as published by the Free Software Foundation; either version 3 of the License, or (at your option) any later
#  version. This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY.
# ##### END GPL LICENSE BLOCK #####

if "bpy" in locals():
    import importlib

    importlib.reload(migrate)  # noqa: F821
    importlib.reload(live_shaders)  # noqa: F821
    importlib.reload(live_presets)  # noqa: F821
    importlib.reload(live)  # noqa: F821
    importlib.reload(emitter_shapes)  # noqa: F821
    importlib.reload(preset_manager)  # noqa: F821
    importlib.reload(preset_mix)  # noqa: F821
    importlib.reload(look_manager)  # noqa: F821
    importlib.reload(sprites)  # noqa: F821
    importlib.reload(settings)  # noqa: F821
else:
    from . import migrate, live_shaders, live_presets, live, emitter_shapes, preset_manager, preset_mix, look_manager, sprites, settings  # noqa: F401

import bpy  # noqa: E402, F401 - its presence in locals() marks a reload


def register():
    migrate.register()
    settings.register()
    live.register()
    emitter_shapes.register()
    preset_manager.register()
    preset_mix.register()
    look_manager.register()
    sprites.register()


def unregister():
    sprites.unregister()
    look_manager.unregister()
    preset_mix.unregister()
    preset_manager.unregister()
    emitter_shapes.unregister()
    live.unregister()
    settings.unregister()
    migrate.unregister()
