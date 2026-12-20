import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
w = bpy.context.window_manager.windows[0]
a = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
r = next(x for x in a.regions if x.type == "WINDOW"); r3 = a.spaces.active.region_3d
sc = bpy.context.scene; cam = sc.camera
pts = [location_3d_to_region_2d(r, r3, cam.matrix_world @ v) for v in cam.data.view_frame(scene=sc)]
xs, ys = [p.x for p in pts], [p.y for p in pts]
print("RECT", round(min(xs),1), round(min(ys),1), round(max(xs),1), round(max(ys),1), "zoom", r3.view_camera_zoom, "reg", r.width, r.height)
