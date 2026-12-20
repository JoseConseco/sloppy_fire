import bpy
s = bpy.context.scene.sloppy_fire
print("LK", s.live_look, s.live_flame_mode, s.live_brightness, s.live_flame_color[:])
bpy.context.preferences.view.show_tooltips_python = False
