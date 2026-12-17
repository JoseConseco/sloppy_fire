#  Turbo Fire - one-click fire and smoke from any mesh
#  (c) 2026 Bartosz Styperek
#
# ##### BEGIN GPL LICENSE BLOCK #####
#  This program is free software; you can redistribute it and/or modify it under the terms of the GNU General Public
#  License as published by the Free Software Foundation; either version 3 of the License, or (at your option) any later
#  version. This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY.
# ##### END GPL LICENSE BLOCK #####

if "bpy" in locals():
    import importlib

    importlib.reload(live)  # noqa: F821
    importlib.reload(sprites)  # noqa: F821
    importlib.reload(fire)  # noqa: F821
else:
    from . import live, sprites, fire

import bpy  # noqa: E402, F401 - its presence in locals() marks a reload


def register():
    fire.register()
    live.register()
    sprites.register()


def unregister():
    sprites.unregister()
    live.unregister()
    fire.unregister()
