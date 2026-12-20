import bpy
s = bpy.context.scene.sloppy_fire
bpy.context.preferences.view.show_tooltips = False
bpy.context.preferences.inputs.use_mouse_continuous = False
s.live_look = "INFERNO"
s.live_flame_color = (1.0, 0.55, 0.15); s.live_brightness = 0.9
print("LR", s.live_look)
