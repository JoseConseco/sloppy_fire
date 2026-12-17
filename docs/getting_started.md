# Getting Started

This video shows the whole workflow in 45 seconds.

<video style="width:100%;max-width:1046px" controls preload="metadata" src="video/getting_started.mp4">
  <track kind="captions" src="video/getting_started.vtt" srclang="en" label="English" default>
</video>
*Make a fire, play it, change it, remove it. Turn on captions with the `CC` button.*

## Steps

1. Select the mesh that should burn.
2. Open the sidebar with `N` and click the `Turbo Fire` tab.
3. Pick the `Style`. `Fire + Smoke` is the default.
4. Click `Make Fire`.
5. Click `Play` in the timeline (or press `Space`, if `Space` plays in your keymap). The fire is simulated while the timeline plays.
6. Change the fire in the same panel. See the [Panel Reference](panel.md).
7. To start again, click `Remove Fire`.

!!! note
    In the video, `Resolution` is 40 to keep it fast. The default is 64.
    The tab names in the sidebar are short (`TF`) because of another add-on. In a normal Blender, the tab says `Turbo Fire`.

## What Make Fire does

- It adds a box around the selected meshes: the **fire domain**. The box is taller than the mesh, so the flames have room to rise.
- It turns the selected meshes into **emitters** of fuel and smoke.
- It gives the domain a fire material.
- It selects the domain, so the panel now shows the settings of this fire.

You can select several meshes. They all burn in the same domain.
