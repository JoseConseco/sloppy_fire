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

At the top are eight **look presets**. A look sets the lighting, the inner glow and the colouring in one click. Each fire preset starts on a look that suits it, and you can pick another one at any time.

| Look | What it gives |
| --- | --- |
| Default | Balanced shading and a soft inner glow. |
| Night | Dark shadows. The fire lights its smoke strongly. |
| Inferno | Deep red flames from a colour ramp. The smoke is coloured by its heat. |
| Soft | Light shadows and a wide, gentle glow. |
| Daylight | Bright, open shadows and no glow. Good for smoke and dust. |
| Cinematic | Film-like orange flames from a colour ramp and a strong glow. |
| Toon | The light comes in a few flat bands, like a cartoon. |
| Blast | Hot smoke glows. Good for explosions. |

A look changes only the settings below. It does not change the simulation, and the fire does not restart.

| Setting | What it does |
| --- | --- |
| Flame Coloring | `Color`: one flame colour, darker where the gas is cooler. `Ramp`: the flames are coloured by their heat with a colour ramp. |
| Flame Color | The colour of the hottest part of the flame (with `Color`). |
| Ramp Start, Ramp End | The heat at the left and the right end of the flame ramp (with `Ramp`). The ramp's alpha fades the flames. |
| Brightness | How bright the flames are. |
| Smoke Coloring | `Flat`: one smoke colour. `Temperature` or `Density`: the smoke is coloured by its heat or its thickness with a colour ramp. |
| Smoke Color | The colour of the smoke (with `Flat`). |
| Smoke Density | How thick the smoke looks. |
| Light Intensity | How bright the light on the smoke is. |
| Shadow | The smoke shades itself from the light, so its billows look round. 0 means flat smoke with no shadows. |
| Ambient | How much light there is inside the shadows. |
| Light Direction | Where the light comes from when the scene has no lamp. |
| Toon Steps | The light comes in this many flat bands. 0 is off. |

The smoke is lit by a lamp of your scene, like Blender's own smoke: the first Point lamp, or else the first lamp of any kind. Move the lamp and the shadows move with it. A Sun lamp lights the smoke from its direction.

#### Inner Glow

The fire lights its own smoke from inside: the smoke near the flames turns warm and bright. Turn it on with the checkbox in the panel header.

| Setting | What it does |
| --- | --- |
| Strength | How brightly the fire lights its smoke. |
| Radius | How far the fire's light reaches, in voxels at `Mid` quality. |
| Detail | 0 gives a soft glow around the fire. 1 makes only the hot smoke itself glow. |

#### EEVEE Preview

In `Solid` shading the fire is drawn by Turbo Fire's own fast GPU shader. It uses the direction of one lamp, but not the lamp's colour or strength.

To see the running fire lit by Blender's lights, switch the 3D View to `Material Preview` or `Rendered` shading. With `EEVEE Preview` on (the default), Turbo Fire copies the fire into a Volume object a few times a second. It has the same material as the bake, so EEVEE (or Cycles) lights it with all the lamps of your scene: their colour, their strength and their shadows.

| Setting | What it does |
| --- | --- |
| EEVEE Preview | Show the running fire as a Volume in `Material Preview` and `Rendered` shading. |
| Preview Rate | Updates per second. Each update copies the fire from the GPU and costs about 20 ms at `Mid` quality, 55 ms at `High`. |

!!! tip
    - In `Material Preview`, turn on `Scene Lights` in the shading popover, or only the studio light lights the smoke.
    - EEVEE draws volumes at a low resolution by default. For a sharper preview, lower `Resolution` under Render Properties > Volumes.
    - The preview object (`…_Preview`) is temporary. It is not rendered with `F12` and it is removed when you bake or remove the fire. Bake the fire to render it.

#### What the bake keeps

`Light Intensity`, `Shadow`, `Ambient`, `Light Direction` and `Toon Steps` change only the viewport. In a render, the lights of your scene light the smoke.

The colours and the inner glow go into the baked fire:

- the flame ramp, the smoke ramp and the smoke colour are copied into the material of the baked volume,
- the inner glow is saved as an extra grid, `fire_light`, and the material makes the smoke glow with it.

The material uses deeper colours than the viewport, because Blender's default AgX view makes bright, saturated colours look pale. Bake again after you change the look.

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

- one OpenVDB file per frame, with the grids `density`, `temperature` and `flame`, and `fire_light` when `Inner Glow` is on,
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
