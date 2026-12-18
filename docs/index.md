# Turbo Fire

Turbo Fire is a Blender extension. It sets any mesh on fire with one click. It has two modes:

- **[Live GPU Fire](live.md)**: the fire runs on your graphics card, right in the viewport, with 75 presets (fire, explosions, smoke, jets, magic, clouds and liquids), up to four particle systems, force objects, coloured smoke and volume filters. Bake it to OpenVDB to render it, or export sprite sheets for game engines.
- **Mantaflow Fire**: Blender's own fire simulation, set up for you. It is described below.

In the Mantaflow mode, you select a mesh and click `Make Fire`. Turbo Fire then makes everything that a fire needs:

- a **fire domain**: a box around the mesh where the fire is simulated,
- the **emitter**: your mesh. It gives off fuel and smoke,
- a **fire material**: flames glow orange and yellow, smoke is dark grey.

The fire is simulated while the timeline plays. You do not need to bake it first.

![The Turbo Fire panel and a burning Suzanne](./img/tf_panel_edit.jpg)
*The Turbo Fire tab in the sidebar, after `Make Fire`.*

## Where to find it

Open the sidebar of the 3D Viewport with `N`. Click the `Turbo Fire` tab on its right edge.

## Next steps

1. [Install](install.md) the extension.
2. Watch the [Getting Started](getting_started.md) video (45 seconds, with a voice-over).
3. Try the [Live GPU Fire](live.md) mode (video with a voice-over).
4. Read what every setting does in the [Panel Reference](panel.md).

Turbo Fire needs Blender 5.2 or newer. It is free software (GPL 3).
