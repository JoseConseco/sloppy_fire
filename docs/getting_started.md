# Getting Started

Your first live fire takes four clicks.

<video style="width:100%;max-width:1280px" controls preload="metadata" poster="video/getting_started_poster.jpg" src="video/getting_started.mp4">
  <track kind="captions" src="video/getting_started.vtt" srclang="en" label="English" default>
</video>
*Select a mesh, pick a preset, start the fire, try another preset. Turn on captions with the `CC` button.*

For a longer tour of every panel, watch the [8-minute video introduction](index.md#video-introduction).

## Steps

1. Select the mesh that should burn. You can also select nothing: Sloppy Fire then makes a new emitter at the 3D cursor.
2. Open the sidebar with `N` and click the `Sloppy Fire` tab.
3. Pick a `Category` and a `Preset`.
4. Click `Add Fire` under the preset pictures. The fire burns at once, in the viewport.

![The Live GPU Fire panel before a fire exists](./img/tf_start.jpg)
*The panel before a fire exists. `Add Fire` starts it.*

To see every preset of the category as a picture, click the picture under `Preset`. A click on a picture picks that preset. You can pick another preset while the fire burns.

![The presets of the Fire category as pictures](./img/tf_picker.jpg)
*Click the picture under `Preset` to pick a preset from its picture.*

## Sample scene: a wall of fire

[smoke_wall.blend](./files/smoke_wall.blend) is a ready scene to start from: a wide wall of fire with thin, wispy smoke above it. Open it, then click `Play` in the sidebar. The fire reaches its full size after about 90 frames.

![A wall of fire with wispy smoke, from the sample scene](./img/sample_whisp.jpg)
*The sample scene after 120 frames. It uses `Fine Smoke` and a `Resolution` of 211: on a slower graphics card, lower the `Resolution`.*

## Next

- `Pause` / `Play` stops and continues the fire. It plays with the timeline: playing the timeline plays the fire too.
- Change the fire in the panels under the buttons: `Simulation`, `Emitters, Forces & Colliders`, `Look` and `Particles`. See [Live GPU Fire](live.md).
- To render the fire, click `Bake to VDB`. See [Baking](live.md#baking).

!!! note
    The tab names in the sidebar are short (`TF`) because of another add-on. In a normal Blender, the tab says `Sloppy Fire`.
