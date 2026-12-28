# Live GPU Fire

The live mode simulates fire, smoke and sparks on your graphics card, right in the viewport. You see the fire at once. There is no baking before you see it, and changes show while it burns.

<video style="width:100%;max-width:1280px" controls muted loop playsinline preload="metadata" poster="../media/live_fire_poster.jpg" src="../media/live_fire.mp4"></video>
*The Bonfire preset on Suzanne, moved in circles while it burns: the fire follows the mesh. [Getting Started](getting_started.md) shows the first steps in a video with a voice-over.*

## Steps

1. Select the mesh that should burn. You can also select nothing: Sloppy Fire then makes a new emitter at the 3D cursor that suits the preset.
2. Open the sidebar with `N` and click the `Sloppy Fire` tab. The `Live GPU Fire` panel is at the top.
3. Pick a `Category` and a `Preset`. Click the picture under them to see all the presets of the category as pictures. There are 121 presets in seven categories: Fire, Explosions, Smoke & Steam, Jets, Magic, Clouds and Liquids. While the scene has no fire, the preset you pick is set at once. When it has one, picking a preset only shows it: click `Apply Preset` under the pictures (red while the picked preset is not applied) to set it. So you can look through the presets without losing a fire you changed. With nothing selected, `Add Fire` makes an emitter at the 3D cursor that suits the category: a bed for fire, a ball for explosions, a flat blob in the air for clouds, a small spout for liquids. These emitters get a black material (`Sloppy Fire Emitter`), so they don't shine through the fire.
4. Pick the `Quality`. `Mid` is a good start. `High` and `Ultra` need a strong graphics card.
5. Click `Add Fire` (under the preset pictures). The fire starts burning at once.
6. Change the settings in the panels below. Most settings act while the fire burns. Settings that say "Restart to apply" start the fire again.
7. When you like the fire, click `Bake to VDB`.

!!! note
    The live fire is drawn only in the viewport. To render it, bake it first. The baked fire renders in EEVEE and Cycles.

## The panel

![The sidebar with the Simulation, Emitters, Look and Particles panels open](./img/tf_panels.jpg)
*Under the buttons are the panels `Simulation`, `Emitters, Forces & Colliders`, `Look`, `Particles`, `Advanced` and `Sprite Export`. Here four of them are open, one at a time.*

| Button | What it does |
| --- | --- |
| Add Fire / Apply Preset (under the preset pictures) | One button that does what fits the selection. With no fire in the scene, or with meshes selected that do not burn yet, it reads `Add Fire` (`Add Fire to Selected`): it makes a fire with the preset shown, from the selected meshes or, with nothing selected, from a new emitter at the 3D cursor. With a fire selected (its box or an emitter) it reads `Apply Preset`: every setting of that fire is set to the preset picked in the list, and the fire restarts. Other fires keep their own settings. `Apply Preset` is red while the picked preset is not the one in use. |
| `In use` (under the picture) | The preset your settings came from, with two buttons: `Reset to Preset` (the arrow) sets every setting back to it, `Update Preset` saves your settings into it (for a built-in preset, your version of it). |
| `Save Snapshot` | Keeps the fire's current settings, so you can compare your later changes with them. See [Compare with a snapshot](#compare-with-a-snapshot). |
| Manage Presets (the icon at the end of the `Preset` row) | Saves your own presets and your versions of the built-in ones. See [Your own presets](#your-own-presets). |
| Compare / Mix (the icon right of `Apply Preset`) | Shows which settings differ from the picked preset and mixes parts of it into yours. See [Compare and mix with a preset](#compare-and-mix-with-a-preset). |
| `Pause` / `Play` | Stops or continues the selected fire only. The other fires stay as they are, so one fire runs fast in a scene with many. To run all fires together, play the timeline (`Space`, or the timeline's own buttons): every fire makes one step per frame, and stopping the timeline pauses them. When the timeline goes back to its first frame, all fires start again. `Esc` in the 3D View pauses everything. A line at the bottom left of the 3D View tells you whether it plays (turn it off with `Status Line` under `Advanced`). |
| Step (the arrow next to `Play`) | Runs one frame of the simulation, so you can look at it frame by frame. |
| `Restart` | Starts the selected fire again from the first step. It also fits the box around the emitters again. To restart all fires, go to the first frame of the timeline. |
| Frame Fire (the magnifier) | Brings the whole fire box into view. |
| `Bake to VDB` | Saves every frame of the scene's frame range (or of `Custom Range`). See [Baking](#baking). Press `Esc` to stop it. |
| `Resume` | Shown after you stop a bake with `Esc`. The bake goes on from the frame where it stopped. See [Stop and resume a bake](#stop-and-resume-a-bake). |
| `Baked Playback` | Shown after a bake. See [Baked playback](#baked-playback). |
| `Remove Live Fire` | Deletes the fire box. Your mesh is not changed. When you delete the mesh that burns, its fire box goes too (`Ctrl` + `Z` brings both back). A baked fire keeps its box. |

The buttons and the settings below them belong to one fire. With more than one fire, the panel shows the name of the one it controls: select one of its emitters or its box to pick another.

#### Another variation

`Seed`, under `Play`, changes the fire but not its settings: another number gives other flames, gusts, bursts and sparks. Click the button beside it (`New Variation`) for a random seed. The same seed gives the same fire again, so write down a number you like. (Fires whose sparks leave smoke trails, such as `Grenade`, can still differ a little from run to run.) `Ctrl` + click goes back to 0, the fire as the preset made it. Applying a preset also sets the seed to 0.

![Four explosions with the same settings and different seeds](./img/seeds.jpg)
*The same preset (`Fireball`) with `Seed` 0, 1, 2 and 3.*

A calm flame such as `Candle` has nothing random in it and looks the same with every seed.

#### Several fires

Each fire has its own settings, its own preset and its own colour ramps, so a campfire and an explosion can burn next to each other:

1. Make the first fire with `Add Fire`.
2. Select the meshes for the second fire. The button under the pictures now reads `Add Fire to Selected`.
3. Pick the second fire's preset in the list.
4. Click `Add Fire to Selected`.

If you skip step 3, the new fire starts as a copy of the settings shown, your changes included. You can also duplicate (`Shift` + `D`): a copy of a burning mesh does not burn yet, and `Add Fire to Selected` gives it a fire with the same settings. If you duplicate the mesh together with its fire box, the copy is a fire of its own at once. To change a fire's preset later, select the fire and use `Apply Preset`.

Each fire is its own simulation, so two fires take about twice the time of one. To work on one of them, use `Play` and `Restart` in the panel: they run only the selected fire. Play the timeline to run all of them. A few settings are for the whole scene, not one fire: `Play With Timeline`, `Move Timeline`, `Status Line`, `Box Handles`, `Symmetric`, `Baked Playback`, `Field Collection`, `EEVEE Preview` and `Preview Rate`. Files from older versions, where all fires shared the scene's settings, are converted when they open: every fire gets a copy of those settings and their animation keys, so the file looks as before.

The line under the buttons shows the grid size and the step count.

### Compare with a snapshot

To check if your last changes made the fire better:

1. Click `Save Snapshot` (under `In use`). It keeps all the settings of the fire, its look and its colour ramps.
2. Go on changing the settings.
3. Click `Showing: Yours` to switch to the snapshot. The button turns red and says `Showing: Snapshot`. Click it again to get your settings back. Click it as often as you like: the fire goes on burning, so you see the difference move.

The snapshot is saved with the .blend file. `Save Snapshot` again (with your settings shown) replaces it; the `X` deletes it.

### Compare and mix with a preset

Pick a preset in the list (it is not applied), then click the icon right of `Apply Preset` to open `Compare / Mix With Preset`. Your settings are not changed when it opens. With the preset in use picked, it shows what you changed.

1. `Play Preview`, the step button and `Restart` at the top run the fire while the dialog stays open, so you see each change move. (The `Play` button of the panel would close the dialog.)
2. The list shows only the groups that differ, with the number of different settings: `Emission`, `Combustion`, `Motion`, `Shredding`, `Smoke`, `Wind and Other`, `Look`, `Filters`, `Particles`. Click the arrow of a group to see your value and the preset's value of each setting.
3. Tick a group to take it from the preset. The fire shows the change at once. Untick it and the group is as it was.
4. The slider of a group sets how far it goes: numbers and colours blend, switches, choices and colour ramps change from 50% on. `Mix All` sets every slider.
5. `OK` keeps what you see. `Cancel` (or `Esc`) puts all your settings back, and the fire as it was when the dialog opened. A change of `Domain Width` or `Domain Height` starts the fire again with a new box (not for a box sized by hand).

The checkbox at the end of a row leaves that one setting out: untick it and your own value stays, whatever its group does. For example, tick `Motion` but untick `Buoyancy` to take the preset's swirls without its strong lift. The group shows how many settings are off.

To take only the look of a preset: tick `Look` and nothing else.

### Your own presets

Click the presets icon at the end of the `Preset` row to open `Manage Presets`:

| Button | What it does |
| --- | --- |
| `Update "<preset>"` | Saves the current settings into the preset in use. For a built-in preset this saves your version of it; the original stays in the add-on. |
| `Save as New...` | Saves the current settings as a new preset: a name, a category and a tooltip. The name of a preset that already exists in that category replaces it. |
| `New Picture` | Takes a new picture for the gallery (your own presets and your versions only). |
| `Restore Default` | Deletes your version of a built-in preset and loads the original. |
| `Delete` | Deletes your own preset and its picture. |
| `Restore All Defaults` | Deletes your versions of all built-in presets. Your own new presets stay. |
| `Folder`, `Reload` | Opens the presets folder; reads it again after you copied preset files into it. |

After `Update` and `Save as New...` (and after `New Picture`) you drag a square over the viewport: that part of the screen becomes the preset's picture. `Esc` or a right click keeps the old picture.

A preset holds every setting of the Simulation, Look and Particles panels and both colour ramps. It does not hold keyframes, and it keeps the emitter shape and the forces of the built-in preset it was made from.

The presets are plain files in your Blender user scripts folder, `presets/sloppy_fire/effects/<Category>/<Name>.json` with `<Name>.png`. They are kept when you update or reinstall Sloppy Fire. Copy them to share a preset.

### Simulation

The settings come in groups, in the order the gas meets them: the box, the emitters, the burning, the motion and the smoke. Click a group's name to open or close it.

#### Domain

The box and its walls.

| Setting | What it does |
| --- | --- |
| Resolution | Voxels along the longest side of the box. More is sharper and slower. `Quality` sets it for you. |
| Fine Smoke | The smoke and the flames at twice the `Resolution`. The motion of the gas is still worked out at the `Resolution`. The fire moves and is shaped as at the `Resolution`, with much sharper edges and smaller detail. Explosions come out about the same size, not exactly the same. At 128 it costs about 1.8 times the time of 128, while a real 256 costs about 4 times. Use it when the fire's motion is good but it looks soft; raise the `Resolution` when you want smaller flames and eddies too. Restarts the fire. |
| Lock Fire Size | Off: sizes and forces are relative to the box, so a bigger box gives a bigger fire with the same look. On: the fire keeps the size it has now. Make the box bigger (edit it by hand) and only the room around the fire grows. The voxels keep their size, so a bigger box has more of them and is slower (at most 640 along the longest side). |
| Fire Size | Shown with `Lock Fire Size`: the length that sizes and forces are measured against. It starts as the longest side of the box. Larger gives a bigger, faster fire in the same box. |
| Domain Width | Room beside the emitters, in emitter sizes. |
| Domain Height | Room above the emitters, in emitter sizes. |
| Follow Emitters | The box moves with its emitters: a meteor, a rocket, a running torch. The smoke stays where it was made and trails behind. The bake keeps it. |
| Follow Object | With `Follow Emitters`: the box follows this object instead of the emitters. It can be animated, parented or constrained. Leave it empty to follow the emitters. |
| Fit Domain To Path | `Restart` makes the box big enough for the emitters' whole animation, instead of moving the box with them. |
| Closed Sides, Closed Top | The sides or the top of the box become walls. Smoke piles up against them and spreads along them instead of leaving the box: a room, a tunnel, smoke under a ceiling. The floor is always closed. |

#### Emission

What comes out of the emitters.

| Setting | What it does |
| --- | --- |
| Emit From | `Surface`: fuel comes from the skin of the mesh. `Volume`: from the whole inside of a closed mesh. |
| Solid Emitters | The emitters become solid: the air flows around them and the fuel comes from a thin layer just outside them. Smoke from a hot ball then flows up around it, meets above it and narrows into a thin, stretched stream as it speeds up, like smoke from a cigarette or a hot stone. Works best with low `Cooling` (the heat keeps lifting the smoke) and emitters at least 10 voxels wide. Needs closed meshes. It also works with emitters that have their own settings or Geometry Nodes attributes. Click `Restart` after you change it. The `Cigarette Smoke` and `Incense` presets use it. |
| Fuel | How much fuel the emitter gives off. |
| Emission Noise | The emitter gives off fuel in moving patches, so the fire flickers. 0: the same amount everywhere, all the time (a bigger, steadier fire). |
| Noise Size | Size of those patches. Larger gives bigger tongues of fire. |
| Noise Speed | How fast the patches move. 0: they stand still. |

<video style="width:100%;max-width:680px" autoplay muted loop playsinline preload="metadata" poster="video/tf_solid_poster.jpg" src="video/tf_solid.mp4"></video>
*`Cigarette Smoke` uses `Solid Emitters`: the smoke flows up around the hot tip, meets above it and narrows into a thin stream.*

#### Timing

Closed at first. Its header shows `Emit For`, so you see at once whether the emitters burn all the time.

| Setting | What it does |
| --- | --- |
| Emit For | Seconds the emitter gives off fuel. 0 means all the time. A short time makes an explosion. |
| Bursts | With `Emit For`: how many times the emitter goes off. Several bursts make a chain of explosions or a cook-off. |
| Burst Gap | Seconds from one burst to the next. |
| Burst Random | Each burst comes a little earlier or later, and is stronger or weaker. The same every time you play. |

<video style="width:100%;max-width:920px" autoplay muted loop playsinline preload="metadata" poster="video/tf_bursts_poster.jpg" src="video/tf_bursts.mp4"></video>
*A TNT blast: `Emit For` 0.15 s with 3 `Bursts`, 0.14 s apart, `Burst Random` 0.9 and `Expansion` 2. High `Vorticity` (15) at a small `Vorticity Size` (0.1) breaks the smoke into a jagged cloud.*

#### Combustion

How the fuel burns.

| Setting | What it does |
| --- | --- |
| Burn Rate | How fast the fuel burns. |
| Flame Life | How long a flame keeps glowing after its fuel has burnt. Longer gives taller tongues. |
| Cooling | How fast the gas cools. More cooling gives shorter flames. |
| Expansion | Burning gas pushes outwards, like a fireball. Use 0 for a normal fire. |

<video style="width:100%;max-width:1260px" autoplay muted loop playsinline preload="metadata" poster="video/tf_expansion_poster.jpg" src="video/tf_expansion.mp4"></video>
*`Cumulus Cloud`: a 0.4 s burst of gas with `Expansion` 4 swells into billows and stays where it is. `Smoke Swirl` 3 breaks the cooled billows into fine detail.*

#### Motion

How the gas moves.

| Setting | What it does |
| --- | --- |
| Buoyancy | How fast hot gas rises. |
| Drag | Slows every motion down, for thick fluids like honey or mud. |
| Vorticity | Small swirls in the smoke. |
| Flame Swirl | Extra swirls inside the flames. |
| Vorticity Size | The size of the swirls that `Vorticity` and `Flame Swirl` strengthen, in 1/64 of the box's longest side (the same unit as `Shred Size` and `Turbulence Size`). At 1 the swirls are the same at any resolution. Higher values give larger, lazier curls. 0 uses the smallest swirls the grid holds: grainy at a high resolution. |
| Smoke Swirl | Swirls only in smoke that has cooled down (no flame, little heat). An explosion's fireball stays round and smooth (keep `Vorticity` low), while the smoke it leaves breaks up into a jagged, detailed cloud. Clouds use it for their fine billows. 0 is off. |
| Smoke Swirl Size | The size of the `Smoke Swirl` eddies, in the same unit as `Vorticity Size`. Small gives fine, jagged detail. |

#### Shredding

Closed at first. Its header shows the `Shredding` strength.

| Setting | What it does |
| --- | --- |
| Shredding | Fast, small gusts in the hot gas only: they tear the flames into narrower, ragged tongues. 0 is off. Try it with a lower `Flame Swirl`. |
| Shred From Heat, Shred Heat Range | How hot the gas must be before shredding starts, and over how much heat it grows to full strength. |
| Shred Size | The size of the gusts. Small gives fine, torn edges. |

#### Smoke

Its header shows `Smoke Amount`.

| Setting | What it does |
| --- | --- |
| Smoke Amount | How much smoke the fire makes. |
| Weight | How fast thick smoke sinks. A high `Weight` with no `Buoyancy` makes a heavy fluid that falls and pools on the floor of the box: ink in water, pours, lava. The Liquids presets work this way. |
| Dissipation | How fast smoke fades away. Low keeps thick billows that pile up. High leaves only fresh smoke: thin and wispy. |

#### Detail

Closed at first. Most fires never need it.

| Setting | What it does |
| --- | --- |
| Sharpness | Keeps small details in flames and smoke. 0 is softer and a little faster. |
| Limiter | How `Sharpness` is kept in bounds. `Clamp` gives crisp detail. `Revert` is smoother, with fewer specks. |

The emitters can move and change shape. Sloppy Fire follows armatures, shape keys and modifiers, and also edits you make while the fire burns.

#### Each emitter's own settings

With several emitters, each one can burn in its own way. In the `Emitters` box, click the arrow next to an emitter's name. Its settings open below it:

| Setting | What it does |
| --- | --- |
| Fuel | How much fuel this emitter gives off. 1 is as the panel says, 0 is none, 2 is twice as much. |
| Smoke | How much smoke this emitter gives off. |
| Heat | How hot its gas is. At 0 its fuel does not ignite. |
| Particles | How many sparks or embers it gives off. 1 is the particle `Rate`, 0 is none. |
| Frame Range | The emitter burns only from `Start` to `End` (both frames included). Before and after, it does nothing. |

You can keyframe these settings, like any other. Changes show while the fire plays.

They work together with the Geometry Nodes attributes below: the two multiply. For example `Fuel` 0.5 and `tf_fuel` 2 give the normal amount.

#### Ready-made moving emitters

`Add Shape`, in the `Emitters` box, adds an emitter that moves by itself, at the 3D cursor. It joins the selected fire. In a scene without a fire, click `Add Fire with a Shape` in the main panel.

![Burning patches, hollow shell, morphing shape and spiral](./img/shapes.jpg)
*Burning Patches, Hollow Shell, Morphing Shape and Spiral.*

| Shape | What it does |
| --- | --- |
| Burning Patches | Only moving patches of the surface burn. Select meshes first to put it on them; with nothing selected you get a ball. `Coverage` sets how much burns. Lower `Detail` for a mesh with many faces. |
| Hollow Shell | A hollow ball with holes that open and move. |
| Morphing Shape | Changes between a box, a ball and a star while it turns. With `Speed` 0 it keeps the shape of `Morph`. |
| Spiral | A tube that winds up and turns. With `Grow Time` it burns from the bottom up. |

The settings are in the modifier of the new object. The shapes follow the timeline, so they move while the fire plays. Each is a normal Geometry Nodes group that you can open and change.

#### Control the emitter with Geometry Nodes

An emitter can tell Sloppy Fire, point by point, how much fire it gives off, where the gas goes and what colour the smoke is.

<video style="width:100%;max-width:1046px" controls muted loop preload="metadata" src="video/gn_explode.mp4"></video>
*A Geometry Nodes simulation zone blows a sphere apart. Each piece burns out while it flies, its gas leaves at the piece's speed and the blast gives one burst of sparks.*

**Sample file:** [exploding_sphere.blend](./files/exploding_sphere.blend) is the scene in this video. Open it and click `Play`. The `Exploding Emitter` modifier on `Burst Emitter` has inputs for `Delay (s)` (when the sphere blows apart), `Speed` and `Speed Up` (how fast the pieces fly out and up), `Gravity` and `Burn Time (s)` (how long a piece burns after the blast).

![The Exploding Emitter node tree in three frames](./img/gn_explode_nodes.jpg)
*The node tree has three parts. The sphere splits into pieces, each with a start velocity. A simulation zone moves the pieces. The last part stores the Sloppy Fire attributes.*

![The nodes that store tf_fuel, tf_velocity and tf_particles](./img/gn_explode_attrs.jpg)
*The last part. `tf_fuel` drops from 1.5 to 0 during `Burn Time` after the blast. `tf_velocity` is the piece's own velocity. `tf_particles` is 60 for the first 0.2 s after the blast, which gives one burst of sparks.*

The quickest way: select the emitter and click `Add Emitter Attributes` in the `Emitters` box. It adds the `Sloppy Fire Emitter` Geometry Nodes modifier, with an input for each attribute: `Fuel`, `Smoke`, `Heat`, `Particles`, `Velocity` (with `Use Velocity`), `Color` (with `Use Color`), `Particle Life` and `Particle Velocity` (with `Use Particle Velocity`). Plug fields into them: a noise texture, `Scene Time`, a simulation zone. You can also add the same group as a node in your own node tree (`Add > Group > Sloppy Fire Emitter`).

It stores these named attributes. You can also store them yourself with the `Store Named Attribute` node:

| Attribute | Type | What it does |
| --- | --- | --- |
| `tf_fuel` | Float | Multiplies the fuel. 1 is as the panel says, 0 is no fire there, 2 is twice as much. |
| `tf_smoke` | Float | Multiplies the smoke the point gives off. |
| `tf_heat` | Float | Multiplies the heat. At 0 the fuel does not ignite there. |
| `tf_velocity` | Vector | The gas leaves the point with this speed and direction, in metres per second, in the object's axes. |
| `tf_color` | Color | The smoke takes this colour. |
| `tf_particles` | Float | How many sparks or embers the point gives off. 1 is the panel's `Rate`, 0 is none. Animate it, for example with `Scene Time`, for a burst at a given moment. |
| `tf_particle_velocity` | Vector | Sparks and embers born at the point start with this speed and direction (metres per second, the object's axes), with a little spread. |
| `tf_particle_life` | Float | Sparks and embers born at the point live this many times the particle `Life`. |

The attributes can be on the points, the faces or the face corners. A point without an attribute uses 1, no velocity of its own and the smoke's own colour. The `Emitters` box shows which attributes an emitter uses.

An attribute that changes over time, for example from `Scene Time` or a simulation zone, follows the timeline. The fire plays with the timeline (`Play With Timeline`), so a simulation zone runs in step with it. For example, a zone can blow the emitter apart and every piece keeps burning while it flies. `Restart` goes back to the first frame.

A light emitter costs almost nothing. With a heavy one (hundreds of thousands of faces) most of the time goes into Blender evaluating its modifiers each frame. Sloppy Fire itself reads only the faces its points sit on.

#### Size the box by hand

Sloppy Fire sizes the box from the emitters (`Domain Width` and `Domain Height`). To give it another size, select the box and drag one of the handles on its faces (red: X, green: Y, blue: Z). An X or Y handle moves both opposite sides, so the box grows around its centre; the top and the bottom move alone. The fire starts again in the new box when you let go. `Ctrl Z` undoes it. You can also go to Edit Mode, move its vertices and go back to Object Mode. `Box Handles` in the `Advanced` panel hides the handles. Turn off `Symmetric` there to move one side at a time.

![The handles on the faces of the selected fire box](./img/tf_handles.jpg)
*Select the box to see its handles. Drag one to move that side of the box.*

In both cases the box stays as you made it: `Restart`, presets and `Quality` no longer change it. `Fit Box To Emitters` at the top of the `Domain` group (`Simulation` panel) goes back to the automatic size.

`Resolution` counts voxels along the longest side, so a bigger box has bigger voxels. Raise `Resolution` to keep the detail.

!!! tip
    With `Follow Emitters`, a fast emitter can leave its smoke behind the box. Give the box more `Domain Width`, or use `Fit Domain To Path` if the path is short.

### Emitters, Forces & Colliders

**Emitters.** The box lists the objects that burn. To add more, select them and click `Add Selected as Emitters`. The `X` next to a name stops that object from burning.

An emitter can be a mesh, a curve, a text or a point cloud. A curve without a bevel burns along its line, a mesh without faces along its edges (or at its vertices), a point cloud at its points. A Geometry Nodes tree that makes points on a mesh object needs `Points to Vertices` at the end, so the points stay in the mesh.

**Wind and jets.**

| Setting | What it does |
| --- | --- |
| Wind | Air movement, in metres per second. The box grows in the wind's direction. |
| Turbulence | Random gusts that break up the flames and the smoke. |
| Turbulence Size | Size of the gusts. |
| Jet | Fuel leaves the emitter with this speed and direction: a burner, a rocket or a flamethrower. 0 means the fire rises by itself. |
| Jet Follows Rotation | The `Jet` is in the emitter's own axes: rotate the emitter to aim the flame, also while the fire burns. With several emitters, the first one aims it. Make the box big enough for every direction you aim at (the box does not turn with the emitter while the fire burns). |

<video style="width:100%;max-width:1280px" controls muted loop playsinline preload="metadata" poster="../media/live_flamethrower_poster.jpg" src="../media/live_flamethrower.mp4"></video>
*The `Flamethrower` preset: a sideways `Jet`, with sparks.*

**Force objects.** Click `Line`, `Eddies`, `Ring` or `Field` under `Add Force`. Sloppy Fire adds an empty at the 3D cursor. Move, turn and scale it like any object. The panel shows the settings of the forces, and so does the `Sloppy Fire Force` panel in the `Object` properties.

| Force | What it does |
| --- | --- |
| Line Force | Pushes the flow away from a line. A negative `Strength` pulls it in. `Flow` carries the flow along the line, in the direction of the arrow. `Radius` is how far from the line it reaches. |
| Ring Force | Rolls the flow around a ring, like a smoke ring: up through the middle and down on the outside, or the other way with a negative `Roll`. `Spin` turns the flow around the ring's axis (a portal, a tornado). The ring is the empty's circle: scale the empty to make it bigger. `Reach` is how far from the ring it works. |
| Eddies | Short swirls that appear, drift and fade inside the empty's box. `Most At Once` is how many there are at the same time, and `Life` is how long one lasts. |
| Vector Field | Moves the flow with the velocities of an `.fga` file, inside the empty's box. `Steer` turns the flow towards the field and never makes it faster than the field. `Push` keeps speeding the flow up along the field. If the field looks scrambled, try `Z Fastest`. |

**Blender force fields.** The live fire also follows Blender's own force fields: `Wind`, `Vortex`, `Force`, `Turbulence` and `Drag`. Add them from `Add > Force Field`, or with the buttons in the second row under `Add Force`; the buttons put the field in the middle of the box. Move, turn, parent and keyframe them like any object. The panel shows their main settings; all of them are in the `Physics` properties.

| Field | What it does in the fire |
| --- | --- |
| Wind | Blows along the field's blue (Z) arrow. With `Shape: Plane` the falloff counts from that plane. |
| Vortex | Swirls the gas around the field's Z axis. A negative `Strength` turns the other way. |
| Force | Pushes the gas away from the field's centre. A negative `Strength` pulls it in. |
| Turbulence | A fixed 3D noise of pushes. `Size` is the size of the noise, `Seed` gives another pattern. |
| Drag | Slows the gas down inside its reach: `Linear` and `Quadratic`. |

`Strength` is in metres per second squared. With `Flow` above 0, `Strength` is a speed instead: the gas is steered to that speed, and `Flow` sets how quickly. `Falloff Power`, `Min Distance` and `Max Distance` work as in Blender. With `Falloff: Tube` the distance counts from the Z axis. The fire uses up to 8 fields. Select a field to change it: its settings are in the `Physics` properties, and the main ones also in this panel.

Every field in the scene moves the fire. To choose which ones, put them in a collection and pick it in `Field Collection`.

<video style="width:100%;max-width:1218px" autoplay muted loop playsinline preload="metadata" poster="video/tf_fields_poster.jpg" src="video/tf_fields.mp4"></video>
*The same fire with no field, and with a `Wind`, a `Vortex` and a `Turbulence` field.*

**Presets with their own forces.** Some presets bring forces with them: `Magic Portal`, `Standing Portal`, `Summoning Circle` and `Ring of Fire` a `Ring Force`, `Arcane Vortex` a strong `Ring Force` above its ring that rolls the flames outward and back over the top (a burning smoke ring), `Fire Tornado`, `Tornado` and `Dust Devil` a `Vortex` field and a `Line Force` up the middle that pulls the column together and lifts it to the top of the box. They are made at the first emitter and are parented to it, so they move with it. Another preset replaces them, and `Remove` deletes them with the fire. If Sloppy Fire made the emitter itself, picking another preset also gives the emitter the shape that preset wants. Your own emitters are never changed. With nothing selected, these presets also make an emitter of the right shape (a ring for the portal and the ring of fire, an upright ring for `Standing Portal`, a ring floating in the air for `Arcane Vortex`, a floating ball for `Energy Orb`, a flat disc for the tornadoes, a cluster of balls for `TNT`, `Cook-Off`, `Pyroclastic Flow` and `Grain Dust Blast`, a group of puffs with a flat base for the puffy clouds, a small glowing tip for `Cigarette Smoke` and `Incense`, and a raised bowl for `Dry Ice Fog`).

<video style="width:100%;max-width:1280px" autoplay muted loop playsinline preload="metadata" poster="video/tf_preset_forces_poster.jpg" src="video/tf_preset_forces.mp4"></video>
*`Fire Tornado` (a `Vortex` field and a `Line Force`) and `Magic Portal` (a `Ring Force`) with the forces they bring.*

<video style="width:100%;max-width:1280px" autoplay muted loop playsinline preload="metadata" poster="video/tf_dry_ice_poster.jpg" src="video/tf_dry_ice.mp4"></video>

*The `Dry Ice Fog` preset: the heavy fog spills over the rim of the bowl and creeps across the floor.*

**Colliders.** Select the meshes that should block the fire and click `Use Selected as Colliders`. Fire and smoke flow around them. Particles bounce off them. Click `X` to remove all colliders. A collider that moves (animated, or dragged while the fire burns) pushes the gas in front of it and pulls it along behind it: a paddle, a car driving through smoke, a hand waving through a flame. Its own deformation (an armature, a modifier) counts too. A collider that jumps (scrubbing the timeline, skipping frames) does not push.

**Masks.** Select closed meshes and click `Use Selected as Masks`. Smoke and fire are erased inside them, but the flow goes through them: a way to cut a hole in the smoke, or to keep a room or a character clear. Masks can move. The `X` next to the button removes them.

### Look

At the top are eight **look presets**, then your own (see [Your own looks](#your-own-looks)). A look sets the lighting, the inner glow and the colouring in one click. Each fire preset starts on a look that suits it, and you can pick another one at any time.

| Look | What it gives |
| --- | --- |
| Default | Balanced shading and a soft inner glow. |
| Night | Dark shadows. The fire lights its smoke strongly. |
| Inferno | Deep red flames from a colour ramp. The smoke is coloured by its heat. |
| Soft | Light shadows and a wide, gentle glow. |
| Daylight | Bright, open shadows and no glow. Good for smoke and dust. |
| Cinematic | Film-like orange flames from a colour ramp, a strong glow, and warm light through the smoke. |
| Toon | The light comes in a few flat bands, like a cartoon, and the smoke has crisp edges. |
| Blast | Hot smoke glows. Good for explosions. |

<video style="width:100%;max-width:1280px" controls muted playsinline preload="metadata" poster="video/tf_looks_poster.jpg" src="video/tf_looks.mp4"></video>
*The Rocket Engine burning while the looks are clicked one by one. At the end, `Flame Color` is turned blue and `Brightness` is raised by hand.*

A look changes only the settings below. It does not change the simulation, and the fire does not restart.

#### Your own looks

Click the presets icon right of the look buttons to open `Manage Looks`. It works like [Manage Presets](#your-own-presets), but only for the settings of the `Look` panel: the lighting, the colours, the inner glow and both colour ramps.

| Button | What it does |
| --- | --- |
| `Update "<look>"` | Saves the `Look` settings into the picked look. For a built-in look this saves your version of it; the original stays in the add-on. |
| `Save as New...` | Saves the `Look` settings as a new look with a name and a tooltip. It gets its own button after the built-in looks. |
| `Restore Default` | Deletes your version of a built-in look and sets the original. |
| `Delete` | Deletes your own look. The settings stay as they are. |
| `Restore All Defaults` | Deletes your versions of all built-in looks. Your own new looks stay. |
| `Folder`, `Reload` | Opens the presets folder; reads the looks again after you copied look files into it. |

The looks are plain files in `presets/sloppy_fire/looks/<Name>.json` in your Blender user scripts folder. An effect preset that you save remembers its look, also your own. To take only the look of another effect preset, use [Compare / Mix](#compare-and-mix-with-a-preset).

| Setting | What it does |
| --- | --- |
| Flame Coloring | `Color`: one flame colour, darker where the gas is cooler. `Ramp`: the flames are coloured by their heat with a colour ramp. |
| Flame Color | The colour of the hottest part of the flame (with `Color`). |
| Ramp Start, Ramp End | The heat at the left and the right end of the flame ramp (with `Ramp`). The ramp's alpha fades the flames. |
| Flame Curve | Bends the flame colours (the ramp, or the `Flame Color` gradient). 0: straight. Above 0: more of the fire takes the hot colours: fuller, brighter flames. Below 0: more of it takes the cool, dark colours: only the hottest core stays bright. |
| Flame Colour From | `Temperature`: hot gas at the base takes the top of the colour, gas that cooled on its way up its red part, and the flames hide what is behind them: separate tongues. `Flame`: the older look, every flame along the view adds up into a brighter, solid sheet. |
| Brightness | How bright the flames are. |
| White Core | How white the hottest flames turn. 0 keeps the flame colour everywhere. |
| Glowing Cracks | The fire glows in the creases between the billows, and their tops get a dark crust. For large, rolling explosions such as `Mushroom Cloud`; smooth fireballs have no creases and change little. Shown in the viewport and in sprites. |
| Smoke Coloring | `Flat`: one smoke colour. `Temperature` or `Density`: the smoke is coloured by its heat or its thickness with a colour ramp. The ramp's alpha sets how opaque the smoke is: alpha 0 at the left end of a `Density` ramp hides thin wisps and keeps dense cores solid; alpha 0 at the left of a `Temperature` ramp makes hot steam clear until it cools. |
| Density Range | The density that counts as fully dense. With `Density` it is the right end of the smoke ramp; in every mode it is the measure of 'thin' for `Density Contrast`. Fire smoke is thin (often below 0.1), clouds and thick smoke reach about 1. You do not have to guess it: run the fire until the smoke looks typical and click the eyedropper next to it. It sets the density that 98% of the smoke stays below. |
| Ramp Curve | Under the smoke ramp: bends it. 0: straight. Above 0: thin (or cool) smoke moves along the ramp sooner, so the common thin smoke gets more of the ramp's colours and alpha. Below 0: only the densest (or hottest) smoke reaches the right end. It moves colours; for crisper smoke use `Density Contrast`. |
| Smoke Color | The colour of the smoke (with `Flat`). |
| Ramp Presets | Above each colour ramp. Click a built-in ramp (`Fire`, `Inferno`, `Cinematic`, `Blue Energy`, `Fairy Blue`, `Grey Smoke`, `Heat Smoke`) or one you saved to use it. `Save Current Ramp...` saves the ramp under a name, for every file (in `presets/sloppy_fire/ramps` of your Blender user scripts folder); the same name replaces the saved ramp. `X` deletes a saved ramp. A saved ramp works for the flames and for the smoke. |
| Smoke Density | How thick the smoke looks. |
| Density Contrast | Thin smoke fades away and dense smoke stays: crisper smoke surfaces, in every `Smoke Coloring`. It changes the opacity, never the colour. Raise `Smoke Density` with it. 'Thin' is measured against `Density Range`: lower that for thin fire smoke, or the contrast hides all of it. |
| Transmitted Light | Light that goes through thick smoke takes on the `Transmitted Colour`, like a sunset seen through smoke. |
| Emission Mask | Lets the fire glow only where the gas is dense (`Density`), hot (`Temperature`) or burning (`Flame`). `Mask Amount` sets how strongly. |
| Scene Lights | The lamps of your scene light the smoke. See [Scene Lights](#scene-lights). |
| Scene Light Gain | How strongly the scene's lamps light the smoke. |
| Light Intensity | How bright all the light on the smoke is. |
| Shadow | The smoke shades itself from the light, so its billows look round. 0 means flat smoke with no shadows. |
| Relief | Makes the shape of the smoke easier to see: the tops of the billows get more light, the creases between them less. Raise `Ambient` too, to see more of it. Shown in the viewport and in sprites, not in a Cycles render of a bake. |
| Relief Size | How large the billows are that `Relief` and `Glowing Cracks` look for, in voxels at Mid quality. |
| Ambient | How much light there is inside the shadows. |
| Edge Fade | The smoke and the fire fade out near the sides and the top of the box, so they never end in a straight edge. 0 is off. The bake keeps it. |
| Bottom Fade | The smoke and the fire fade out towards the floor of the box. Use it when a wall of smoke or a fire that starts below the box would end in a straight line at the bottom. 0 is off. The bake keeps it. |
| Ray Quality | How many samples each ray through the fire takes. Higher is smoother and slower. Lower it if the viewport is slow. |
| Pixelate | Draws the fire in blocks of this many pixels, for a retro, pixel-art look. 0 is off. |
| Light Direction | Where the key light comes from. It is used when no lamp of the scene lights the smoke. |
| Toon Steps | The light comes in this many flat bands. 0 is off. |

![The Ramp Presets popover with built-in and saved ramps](./img/tf_ramp_presets.jpg)
*`Ramp Presets`: built-in ramps, your saved ramps with `X` to delete them, and `Save Current Ramp...`.*

#### Smoke colour per emitter

The Look panel lists the emitters under `Smoke Colour per Emitter`. Tick an emitter and pick a colour: its smoke takes on that colour. Where two coloured plumes meet, the colours mix. Smoke from emitters you don't tick has the normal `Smoke Color`.

<video style="width:100%;max-width:1280px" autoplay muted loop playsinline preload="metadata" poster="video/tf_dye_poster.jpg" src="video/tf_dye.mp4"></video>
*Three spheres with their own smoke colour, turning around a parent empty, slowly at first and then faster. Where the plumes meet, the colours mix.*

The bake keeps the colours, in the grids `dye` and `dye_weight`. In Cycles, more `Volume Bounces` (Render > Light Paths) make coloured smoke brighter.

#### Scene Lights

With `Scene Lights` on (the default), the lamps of your scene light the smoke in the viewport. Sloppy Fire uses the 4 lamps that light the fire most: a strong lamp far away can beat a weak lamp nearby. The panel lists the lamps it uses, and the ones it leaves out.

- **Point** lamps light the smoke from their position. The light gets weaker with distance, as in a render.
- **Spot** lamps also have their cone and its blend.
- **Area** lamps light only the side they face.
- **Sun** lamps light the smoke from their direction, with no falloff.
- Every lamp has its own colour, strength and shadows in the smoke. Move a lamp or change its colour, and the smoke changes at once.

When the scene has no visible lamp, or `Scene Lights` is off, a white key light from `Light Direction` lights the smoke. Then the panel shows `Add Render Sun`: it adds a sun lamp that shines from `Light Direction`, so the render is lit like the viewport.

<video style="width:100%;max-width:1206px" autoplay muted loop playsinline preload="metadata" poster="video/tf_lights_poster.jpg" src="video/tf_lights.mp4"></video>
*A blue and an orange point lamp circle the smoke. With `Scene Lights` on, the smoke takes their colours and its lit side follows them.*

The direction, the falloff and the colours match a render. The brightness is close, but not the same: use `Scene Light Gain` to match it by eye. This works in every shading mode, at the full speed of the simulation.

#### Inner Glow

The fire lights its own smoke from inside: the smoke near the flames turns warm and bright. Turn it on with the checkbox in the panel header.

| Setting | What it does |
| --- | --- |
| Strength | How brightly the fire lights its smoke. |
| Radius | How far the fire's light reaches, in voxels at `Mid` quality. |
| Detail | 0 gives a soft glow around the fire. 1 makes only the hot smoke itself glow. |

#### EEVEE Preview

Sloppy Fire's own renderer draws the running fire in every shading mode, lit by up to 4 lamps (see `Scene Lights`). It is fast, but it is not EEVEE.

To see the running fire close to how the render will look, turn on `EEVEE Preview` (it is off by default) and switch the 3D View to `Material Preview` or `Rendered` shading. Sloppy Fire then copies the fire into a Volume object a few times a second. It has the same material as the bake, so EEVEE (or Cycles) lights it with all the lamps of your scene and it casts real shadows. In `Solid` shading nothing changes and it costs nothing.

It is slower: each copy takes about 20 ms at `Mid` quality and 55 ms at `High`. Lower `Preview Rate` if the viewport gets slow.

| Setting | What it does |
| --- | --- |
| EEVEE Preview | Show the running fire as a Volume in `Material Preview` and `Rendered` shading. |
| Preview Rate | Copies per second. Fewer copies: a faster viewport, a less smooth preview. |

!!! tip
    - In `Material Preview`, turn on `Scene Lights` in the shading popover, or only the studio light lights the smoke.
    - EEVEE draws volumes at a low resolution by default. For a sharper preview, lower `Resolution` under Render Properties > Volumes.
    - The preview object (`…_Preview`) is temporary. It is not rendered with `F12` and it is removed when you bake or remove the fire. Bake the fire to render it.

#### Volume Filters

Filters change what you see and what you bake. They don't change the simulation, so you can turn them off again at any time.

| Setting | What it does |
| --- | --- |
| Sharpen | Crisper detail. Negative values blur. |
| Sharpen What | Sharpen the smoke and the fire, only the smoke, or only the fire. |
| Dilate | Grows the smoke and the fire by this many voxels. Negative values make them thinner. |
| Dilate What | Grow the smoke and the fire, only the smoke, or only the fire. |
| Motion Blur | Smears the smoke and the fire along their motion, over this many frames of shutter. |
| Hot Smoke Thins | The smoke thins out where it is hot, so the flames show through. |
| Slice | Keeps only a band of the volume along the box's X, Y or Z axis: a cut-away look. `From` and `To` set the band, and `Softness` fades its edges. |

![A fire with no filter, with Slice and with Pixelate](./img/tf_filters.jpg)
*No filter, `Slice` along Y, and `Pixelate` (a look setting) at 8 pixels.*

#### What the bake keeps

`Scene Light Gain`, `Light Intensity`, `Shadow`, `Ambient`, `Light Direction`, `Toon Steps`, `Ray Quality` and `Pixelate` change only the viewport. In a render, the lights of your scene light the smoke.

These go into the baked fire:

- the flame ramp, the smoke ramp, the smoke colour, `Density Contrast`, `Emission Mask` and `Transmitted Light` are copied into the material of the baked volume,
- the inner glow is saved as an extra grid, `fire_light`, and the material makes the smoke glow with it,
- the volume filters, the edge fade and the smoke colours per emitter are saved in the grids.

The material uses deeper colours than the viewport, because Blender's default AgX view makes bright, saturated colours look pale. Bake again after you change the look.

### Particles

The settings are in groups. Settings that do nothing with the current choices are grey.

| Setting | What it does |
| --- | --- |
| Particles | `None`, `Sparks` (fast, they fall down), `Embers` (slow, they float up with the hot air), `Ash` (grey flakes that drift and settle) or `Debris` (heavy dark bits thrown out by a blast). Picking one sets the values below. |
| **Spawn** | |
| Rate | New particles per second. |
| Speed | Launch speed, in metres per second. |
| Life | Seconds a particle lives. |
| Spread | The directions the particles start in: 0 is straight up, 1 is every way. |
| Start With Flow | How much of the speed of the gas around it a new particle takes. |
| **Motion** | |
| Follow Flow | How strongly the hot air carries the particles. |
| Gravity | Pull down, in metres per second squared. |
| Flutter | Random wobble. Embers and ash use it. |
| **Collision** | |
| Ground | Where the particles hit the ground: the floor of the box, a ground at `Ground Height` (world Z), or no ground. |
| Collide | The particles bounce off colliders. |
| Bounce | How much speed a particle keeps when it bounces. |
| Friction | How much sliding speed a particle loses on the ground or a collider. |
| Die On Hit | A particle dies when it hits the ground or a collider, instead of bouncing. |
| **Trail** | |
| Smoke Trail | Each particle leaves a thin line of smoke. |
| Heat Trail | Each particle heats the air it passes: the air rises and glows a little. |
| Fuel Trail | Each particle leaves burning fuel: fire and smoke along its path, like burning debris. |
| Impact Sparks | A particle that hits the ground or a collider throws this many new particles (on average). They are slower and live shorter, so a chain of hits dies out. |
| Impact Scatter | Speed of the new particles, as a part of the speed of the hit. |
| Impact Smoke | A puff of smoke where a particle hits. |
| Impact Fire | A small flame where a particle hits: burning debris sets the ground on fire for a moment. |
| Min Impact Speed | Slower hits leave nothing. Particles that only roll or settle do not count. |
| **Look** | |
| Style | `Streaks` (short lines along the motion) or `Dots` (round dots, as big as `Render Size`). |
| Colour | `Kind`: the colour of the particle kind. `Over Life`: from `Start Colour` to `End Colour` as the particle ages. |
| Glow | How bright the particles are. |
| Streak | The length of a streak in the viewport. |
| Render Size | The radius of a particle, in metres. |
| Size Random | Some particles are smaller, down to (1 - this) x `Render Size`. |
| Size At End | The size when the particle dies, x `Render Size`. The size changes over its life. |

The three trails can be mixed, and each costs a little speed. The bake keeps the colours and the sizes.

Particles keep flying after they leave the box, until their life ends.

<video style="width:100%;max-width:1280px" autoplay muted loop playsinline preload="metadata" poster="video/tf_particles_poster.jpg" src="video/tf_particles.mp4"></video>
*The `Particles` panel: `Sparks`, `Embers`, `Ash` and `Debris` picked one after another while the fire burns. The viewport background is dark here, so the small particles show.*

**More particle systems.** Click `Add Particle System` for a second, third or fourth kind of particle in the same fire, for example sparks and ash and debris from one explosion. Each system has all the settings above. The `X` removes it.

### Animate the settings

Every setting in the panel can be keyframed: hover over it and press `I`. The fire follows the keyframes while it plays with the timeline, and the bake keeps them. For example, key `Fuel` from 0 to 2 to light a fire slowly, or key the `Flame Colour` to change the colour of the flames. Force objects and Blender force fields can be keyframed too.

**Flicker, pulse and other changes over time.** Blender's F-curve modifiers change a setting by themselves, without many keyframes:

1. Hover over the setting (for example `Fuel`) and press `I` to add one keyframe.
2. Open a `Graph Editor` and select the setting's curve.
3. In the Graph Editor sidebar (`N`), open the `Modifiers` tab and click `Add Modifier`.

| Modifier | What it gives |
| --- | --- |
| Noise | Random flicker: a fire that flares up and dies down. `Strength` is how much (the value moves about a tenth of it each way), `Scale` how slow. |
| Built-In Function (Sine) | A steady pulse: a breathing fire, a glowing heart. Turn on `Additive` so it adds to the keyed value. `Amplitude` is how much, `Phase Multiplier` how fast. |
| Cycles | Repeats the keyframes for ever: key one puff, get a puff every few seconds. |
| Stepped | Holds each value for some frames: sudden jumps instead of smooth changes. |

Keyframes and modifiers also work on force objects (`Strength`, `Flow`) and on Blender force fields. A driver (`Ctrl` + `D` on a setting) can link a setting to anything else in the scene, for example `Fuel` to the scale of an object.

### Advanced

| Setting | What it does |
| --- | --- |
| Speed | Simulation time per step. 1 is real time at 24 frames per second. |
| Play With Timeline | Playing the timeline plays all fires, one step per frame. Back at the first frame they start again, also when you jump there by hand (`Shift` + `Left`) while the timeline is stopped. On by default. When it is off, only `Play` in the panel runs a fire. |
| Move Timeline | While a fire runs with `Play` in the panel, the timeline moves along with it, so animated settings and emitters, Geometry Nodes simulation zones and `Scene Time` follow the fire. `Restart` goes back to the first frame. |
| Substeps | Steps per update. More gives finer, livelier detail and is slower. New scenes start with 4. |
| Pressure Solver | How the pressure is solved: what keeps the gas from squeezing together. `Multigrid` (the default) also solves it on smaller copies of the grid. It is exact at any resolution, so a fire looks nearly the same at `Mid` and `Ultra`, and on big grids it is faster. `Jacobi` is the solver of older versions: with few iterations the flow is less exact, and the fire gets taller and faster at high resolutions. |
| Pressure Cycles | `Multigrid`: cycles per step. 2 is nearly exact; 1 is faster and a little looser. |
| Pressure Iterations | `Jacobi`: more keeps the flow tighter. It costs speed. |
| Half Precision | Stores the in-between results of each step with 16 bit numbers. About 13% faster on big grids and a quarter less GPU memory; the fire changes by 1-2%. On by default. |
| Adaptive Height | Simulates only the part of the box that holds fire or smoke, from the floor up, with a margin. The fire is faster until the smoke reaches the top of the box (a candle about 15%, a campfire up to 2 times in its first seconds). The result is nearly the same. On large grids (`Fine Smoke`, or a `Resolution` above about 192) the empty space around the smoke is skipped too: a `Mushroom Cloud` at 192 with `Fine Smoke` runs 2 to 3 times as fast. This saves time, not video memory. Not used with `Follow Emitters` or `Closed Top`. |
| Frame Step | The bake writes a VDB file only every this many frames. The frames between show the last written frame, and use no extra disk space. The simulation still runs every frame. |
| Custom Range | Bake only the frames from `Start` to `End`. The fire still starts at the scene's first frame, so it is already burning at `Start`. Off: the bake writes the scene's frame range. |
| Start, End | The first and the last frame the bake writes, with `Custom Range` on. `Start` is never before the scene's first frame. |
| Seamless Loop | The bake loops: it simulates `Loop Blend` frames past the last frame and blends them into the first frames, so the last frame flows into the first. For game effects and backgrounds. Only the bake loops, not the live preview. Particles do not blend. |
| Loop Blend | Frames over which the end blends into the start. Longer gives a softer seam. The blend takes at most half of the frame range. |
| Status Line | The line at the bottom left of the 3D View: playing or paused, the step and how long one step takes. |

<video style="width:100%;max-width:660px" autoplay muted loop playsinline preload="metadata" poster="video/tf_loop_poster.jpg" src="video/tf_loop.mp4"></video>
*A bonfire baked with `Seamless Loop` (frames 101 to 148, `Loop Blend` 12), played three times: the last frame flows into the first. The sparks do not loop.*

## Baking

`Bake to VDB` runs the fire again from the start, for every frame of the scene's frame range. It writes:

- one OpenVDB file per frame, with the grids `density`, `temperature`, `flame` and `velocity`, and `fire_light` when `Inner Glow` is on,
- one PLY file per frame for each particle system.

The files go into the folder `sloppy_fire_cache/<fire name>/vdb` next to the .blend file. If the .blend file is not saved yet, they go into the system's temporary folder. Save the file before you bake if you want to keep the bake.

After the bake there are new objects:

- **…_Baked**: a volume object with the fire material. It plays the VDB files with the timeline.
- one object per particle system (**…_Sparks**, **…_Embers**, **…_Ash**, **…_Debris**): the particles, loaded by Geometry Nodes, with a matching material.

If you change a simulation setting after the bake, the panel shows *Settings changed since the bake: bake again*. Look settings don't need a new bake in the viewport.

#### Bake part of the frames

Turn on `Custom Range` (in `Advanced`) and set `Start` and `End`. The fire still starts at the scene's first frame. Until `Start` it only runs, and nothing is written. Then the bake writes the frames from `Start` to `End`. The baked volume starts at `Start`.

Use it to skip the first frames, while the fire grows, or to bake a long scene in parts.

#### Stop and resume a bake

Press `Esc` to stop a bake. The frames written so far stay, and the baked volume plays them. Sloppy Fire also saves the state of the fire next to the VDB files (`resume.json` and `resume_….npz`).

Then `Resume` shows next to `Bake to VDB`. Click it and the bake goes on from the frame where it stopped. The new frames join the old ones: you get one bake, the same as if it never stopped.

| | |
| --- | --- |
| When `Resume` shows | After a stopped bake, while the simulation settings, the box and the scene's first frame are the same as then. |
| What it keeps | The frame range, `Seamless Loop` and the speed of the stopped bake, even if you change them before you resume. |
| `Bake to VDB` | Starts a new bake. The saved state is deleted. |
| Disk space | The saved state is a few MB up to a few hundred MB at high resolution. It is deleted when the bake ends. |

!!! note
    `Resume` hides when you change a simulation setting. Change it back and `Resume` shows again. Moving an emitter by hand is not checked: resume only with the scene as it was.

#### Baked playback

With `Baked Playback` on (the default), the viewport plays the bake with the same renderer as the live fire. Scrub the timeline in both directions. Look settings, lights, the inner glow and the filters act on the baked frames at once. Turn it off to see Blender's own display of the volume object.

#### Motion blur

The `velocity` grid gives the baked fire motion blur. Turn on `Motion Blur` in the render settings (Cycles or EEVEE): fast fire and smoke get smeared along the way they move. To make the blur stronger or weaker, change `Velocity Scale` in the volume's data settings.

## Sprite Export

The `Sprite Export` panel saves the fire as images for game engines: one sprite sheet, or one image per frame.

| Setting | What it does |
| --- | --- |
| Source | `Simulate` runs the fire again from the start. `Baked` reads the frames of the bake. |
| Layout | `Sheet`: all frames in one image, in `Columns` x `Rows`. `Sequence`: one image per frame. |
| Cell Size | The size of one frame, in pixels. |
| First Frame | The frames before the first exported one. Let the fire grow first. |
| Frame Step | The frames between two exported frames. |
| Seamless Loop | Fades the end into the start over this many frames, so the sheet loops. Start the loop after the fire has filled the frame. |
| View | `Auto Fit`: a front view, framed tightly around all exported frames. `Camera`: the scene camera. |
| Folder, Format | Where the files go. `PNG` and `TGA` use the scene's view transform for colour passes. `EXR` is linear. |
| Straight Alpha | For EXR: colours not multiplied by alpha. Off gives premultiplied colours, the best for additive or premultiplied blending. PNG and TGA files always have straight alpha. |
| Bloom | A soft glow around bright fire. |
| Vignette | Fades towards the edges of each frame, so nothing ends in a hard line. |
| Posterize | Only this many levels per colour channel: a flat, stylised look. 0 is off. |

The passes:

| Pass | What it holds |
| --- | --- |
| Full Image | The fire as the viewport shows it. |
| Smoke, Flames | Only the lit smoke, or only the glowing fire. |
| Alpha | How opaque the fire is, in grey. |
| Masks | R: smoke coverage, G: flames, B: heat. |
| Depth | The distance to the smoke's surface: 0 is the nearest, 1 the farthest point in all frames. |
| Normal From Density | The normal of the smoke's surface in view space, as in a normal map. |
| Motion Vectors | The motion of each pixel per frame, in R and G. 0.5 means no motion. Use them for smooth frame blending. |
| Six-Way Lightmaps | Two sheets for lit smoke in Unity's VFX Graph: light from the right, top and back with alpha, and from the left, bottom and front with the flames. |

![One frame of a bonfire in every pass](./img/tf_sprites.jpg)
*One frame of a bonfire in every pass. The colour passes are shown over a dark background, the data passes without their alpha.*

Data passes (Masks, Depth, Normal, Motion Vectors, Six-Way) are linear data: turn off sRGB when you import them. A `_sprites.json` file next to the images lists the frame count, the layout, the motion vector range and the files.

Click `Export Sprites`. The folder button opens the folder. The plane button adds a **flipbook plane** at the 3D cursor: it plays the last exported sheet with the timeline.

## Good to know

- The live fire needs a graphics card that runs Blender's compute shaders. It was tested on an NVIDIA RTX 3060 with Blender 5.2.
- In Material Preview, Blender gives no depth to test against, so the live fire is drawn in front of meshes there. In Solid view, meshes hide the fire behind them.
- Very thin colliders can leak. Give them some thickness.
