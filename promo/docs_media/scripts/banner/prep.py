import bpy, sys
from bpy_extras.view3d_utils import location_3d_to_region_2d
live = sys.modules["bl_ext.user_default.sloppy_fire.live"]
w = bpy.context.window_manager.windows[0]
print("window", w.width, w.height)
a = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
if len(w.screen.areas) > 1:
    r = next(x for x in a.regions if x.type == "WINDOW")
    with bpy.context.temp_override(window=w, area=a, region=r):
        bpy.ops.screen.screen_full_area(use_hide_panels=True)
a = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
sp = a.spaces.active
sp.show_region_ui = sp.show_region_toolbar = sp.show_region_header = False
if hasattr(sp, "show_region_tool_header"): sp.show_region_tool_header = False
ov = sp.overlay
for k in ("show_floor", "show_axis_x", "show_axis_y", "show_axis_z", "show_cursor", "show_extras", "show_outline_selected",
          "show_object_origins", "show_text", "show_stats", "show_annotation", "show_relationship_lines", "show_wireframes", "show_bones"):
    if hasattr(ov, k): setattr(ov, k, False)
ov.wireframe_opacity = 0.0
sp.show_gizmo = False
for o in bpy.context.selected_objects: o.select_set(False)
sc = bpy.context.scene
sc.camera.data.passepartout_alpha = 1.0
sp.region_3d.view_perspective = "CAMERA"
bpy.context.preferences.view.show_tooltips_python = False
print("area", a.width, a.height)
