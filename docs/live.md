# Live GPU Fire

The live mode simulates fire, smoke and sparks on your graphics card, right in the viewport. You see the fire at once. There is no baking before you see it, and changes show while it burns.

<video style="width:100%;max-width:1046px" controls preload="metadata" src="video/live.mp4">
  <track kind="captions" src="video/live.vtt" srclang="en" label="English" default>
</video>
*Pick a preset, start it, try other presets, bake it, render it. Turn on captions with the `CC` button.*

## Steps

1. Select the mesh that should burn.
2. Open the sidebar with `N` and click the `Turbo Fire` tab. The `Live GPU Fire` panel is at the top.
3. Pick a `Category` and a `Preset`. There are 50 presets in five categories: Fire, Explosions, Smoke & Steam, Jets and Magic.
4. Pick the `Quality`. `Mid` is a good start. `High` and `Ultra` need a strong graphics card.
5. Click `Live GPU Fire`. The fire starts burning at once.
6. Change the settings in the panels below. Most settings act while the fire burns. Settings that say "Restart to apply" start the fire again.
7. When you like the fire, click `Bake to VDB`.

!!! note
    The live fire is drawn only in the viewport. To render it, bake it first. The baked fire renders in EEVEE and Cycles.

## The panel

| Button | What it does |
| --- | --- |
| `Pause` / `Play` | Stops or continues the simulation. |
| `Restart` | Starts the fire again from the first step. It also fits the box around the emitters again. |
| `Bake to VDB` | Saves every frame of the scene's frame range. See [Baking](#baking). Press `Esc` to stop it. |
| `Remove Live Fire` | Deletes the fire box. Your mesh is not changed. |

The line under the buttons shows the grid size and the step count.

### Simulation

| Setting | What it does |
| --- | --- |
| Resolution | Voxels along the longest side of the box. More is sharper and slower. `Quality` sets it for you. |
| Domain Width | Room beside the emitters, in emitter sizes. |
| Domain Height | Room above the emitters, in emitter sizes. |
| Emit From | `Surface`: fuel comes from the skin of the mesh. `Volume`: from the whole inside of a closed mesh. |
| Fuel | How much fuel the emitter gives off. |
| Burn Rate | How fast the fuel burns. |
| Buoyancy | How fast hot gas rises. |
| Vorticity | Small swirls in the smoke. |
| Flame Swirl | Extra swirls inside the flames. |
| Cooling | How fast the gas cools. More cooling gives shorter flames. |
| Smoke Amount | How much smoke the fire makes. |
| Expansion | Burning gas pushes outwards, like a fireball. Use 0 for a normal fire. |
| Emit For | Seconds the emitter gives off fuel. 0 means all the time. A short time makes an explosion. |
| Sharpness | Keeps small details in flames and smoke. 0 is softer and a little faster. |

### Forces & Colliders

| Setting | What it does |
| --- | --- |
| Wind | Air movement, in metres per second. The box grows in the wind's direction. |
| Turbulence | Random gusts that break up the flames and the smoke. |
| Turbulence Size | Size of the gusts. |
| Jet | Fuel leaves the emitter with this speed and direction: a burner, a rocket or a flamethrower. 0 means the fire rises by itself. |
| Use Selected as Colliders | The selected meshes block the fire and the smoke. Click `X` to remove all colliders. |

### Look

| Setting | What it does |
| --- | --- |
| Flame Color | The colour of the hottest part of the flame. |
| Brightness | How bright the flames are. |
| Smoke Color | The colour of the smoke. The baked fire uses it too. |
| Smoke Density | How thick the smoke looks. |
| Shadow | The smoke shades itself from the light, so its billows look round. 0 means flat smoke with no shadows. |
| Ambient | How much light there is inside the shadows. |
| Light Direction | Where the light comes from when the scene has no lamp. |

The smoke is lit by a lamp of your scene, like Blender's own smoke: the first Point lamp, or else the first lamp of any kind. Move the lamp and the shadows move with it. A Sun lamp lights the smoke from its direction.

`Shadow`, `Ambient` and `Light Direction` change only the viewport. The baked fire gets its shadows from the lights in your scene, in EEVEE and Cycles.

### Sparks & Embers

| Setting | What it does |
| --- | --- |
| Particles | `None`, `Sparks` (fast, they fall down) or `Embers` (slow, they float up with the hot air). Picking one sets the values below. |
| Rate | New particles per second. |
| Speed | Launch speed, in metres per second. |
| Life | Seconds a particle glows. |
| Follow Flow | How strongly the hot air carries the particles. |
| Gravity | Pull down, in metres per second squared. |
| Flutter | Random wobble. Embers use it. |
| Glow | How bright the particles are. |
| Streak | The length of the trail in the viewport. |
| Render Size | The radius of a baked particle, in metres. |

### Advanced

| Setting | What it does |
| --- | --- |
| Speed | Simulation time per step. 1 is real time at 24 frames per second. |
| Substeps | Steps per update. More is more stable and slower. |
| Pressure Iterations | More keeps the flow tighter. It costs speed. |

## Baking

`Bake to VDB` runs the fire again from the start, for every frame of the scene's frame range. It writes:

- one OpenVDB file per frame, with the grids `density`, `temperature` and `flame`,
- one PLY file per frame with the sparks and embers, if `Particles` is not `None`.

The files go into the folder `turbo_fire_cache/<fire name>/vdb` next to the .blend file. If the .blend file is not saved yet, they go into the system's temporary folder. Save the file before you bake if you want to keep the bake.

After the bake there are two new objects:

- **…_Baked**: a volume object with the fire material. It plays the VDB files with the timeline.
- **…_Sparks**: the particles, loaded by Geometry Nodes, with a glowing material.

## Good to know

- The live fire needs a graphics card that runs Blender's compute shaders. It was tested on an NVIDIA RTX 3060 with Blender 5.2.
- Sparks disappear when they leave the box.
- The fire follows moving emitters, but not deforming ones (for example a mesh bent by an armature).
- Very thin colliders can leak. Give them some thickness.
