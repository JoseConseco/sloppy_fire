"""Docs recording scene, step 2 of 2: widen the view, deselect, leave the sidebar closed on the Item tab."""


import bpy

import agent_lib as agent

sc = bpy.context.scene
view3d = next(a for a in bpy.context.window.screen.areas if a.type == "VIEW_3D")
sp = view3d.spaces.active
rv = sp.region_3d

rv.view_distance *= 1.9
rv.view_location.z += 0.5
bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.objects.active = None
sp.show_region_ui = False  # closed on the Item tab (set by step 1)
print("step 2 done: view", round(rv.view_distance, 2))
