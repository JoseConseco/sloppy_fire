# Mantaflow Panel

The `Mantaflow Fire` panel sets up Blender's own fire simulation (Mantaflow) for you. It is in the `Turbo Fire` tab of the 3D Viewport's sidebar (`N`), under the `Live GPU Fire` panel. The live mode has its own [page](live.md).

## Steps

1. Select the mesh that should burn.
2. Pick the `Style`. `Fire + Smoke` is the default.
3. Click `Make Fire`.
4. Click `Play` in the timeline. The fire is simulated while the timeline plays. You do not need to bake it first.
5. Change the fire in the same panel. To start again, click `Remove Fire`.

`Make Fire` makes everything that a fire needs:

- a **fire domain**: a box around the mesh where the fire is simulated. The box is taller than the mesh, so the flames have room to rise,
- the **emitter**: your mesh. It gives off fuel and smoke,
- a **fire material**: flames glow orange and yellow, smoke is dark grey.

You can select several meshes. They all burn in the same domain. The panel has two states.

## Before Make Fire

Select one or more meshes. The panel shows the settings for a new fire.

![The panel before Make Fire](./img/tf_manta_new.jpg)
*Settings for a new fire, under the `Live GPU Fire` panel. `Make Fire` is marked.*

| Setting | What it does | Default |
|---|---|---|
| `Style` | `Fire + Smoke`: flames that leave smoke. `Fire`: flames only. `Smoke`: smoke only. | Fire + Smoke |
| `Resolution` | Voxels along the longest side of the domain. Higher is finer and slower. | 64 |
| `Height` | Room above the mesh for the flames, in multiples of the mesh size. | 4.0 |
| `Fuel` | How much fuel the emitter gives off. Not shown for `Smoke`. | 1.0 |
| `Brightness` | Emission strength of the flames. Not shown for `Smoke`. | 3.0 |
| `Smoke Density` | How thick the smoke renders. | 2.0 |
| `Make Fire` | Makes the domain, the emitter and the material. | |

## After Make Fire

Select the fire domain, or one of its emitters. The panel now edits this fire.

![The panel after Make Fire](./img/tf_manta_edit.jpg)
*Settings of an existing fire, at frame 45. The domain is selected.*

| Setting | What it does | Start value |
|---|---|---|
| `Resolution` | Detail of the simulation. Higher is finer and slower. | from the new-fire settings |
| `Vorticity` | Small swirls in the smoke. | 0.1 |
| `Flame Swirl` | Swirls in the flames. Higher makes the fire wilder. | 0.5 |
| `Speed` | How fast the fuel burns. | 0.75 |
| `Flame Smoke` | How much smoke the flames make. | 1.0 |
| `Brightness` | Emission strength of the flames. | from the new-fire settings |
| `Smoke Density` | How thick the smoke renders. | from the new-fire settings |
| `Flame Color` | The color of the flames, from cool (left) to hot (right). | dark red, orange, yellow |
| `Remove Fire` | Deletes the domain and its material. The meshes become plain meshes again. | |

A fire with the `Smoke` style has no flames, so it does not show `Flame Swirl`, `Speed`, `Flame Smoke`, `Brightness` and `Flame Color`.

Changing a simulation setting (`Resolution` to `Flame Smoke`) clears the simulation. Go to frame 1 and press `Play` again.
`Brightness`, `Smoke Density` and `Flame Color` are material settings. They change the picture at once.
