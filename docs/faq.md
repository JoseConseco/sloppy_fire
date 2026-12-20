# FAQ

Short answers to "what is the difference between X and Y?" questions. The settings themselves are described in [Live GPU Fire](live.md).

## Smoke

### Smoke Amount or Smoke Density?

`Smoke Amount` (Simulation, `Smoke`) sets how much smoke the fire **makes**. `Smoke Density` (Look) sets how thick the smoke **looks**.

- `Smoke Amount` is part of the simulation. The smoke it makes moves with the flow, sinks with `Weight` and fades with `Dissipation`. It is in the bake. A change acts only on new smoke: the smoke already in the box stays.
- `Smoke Density` only draws the same smoke more or less opaque. It acts at once on all the smoke, the fire does not restart, and the bake does not have to be made again: it is the `Density` of the bake's material. It also makes the shadows inside the smoke darker.

Use `Smoke Density` when the smoke has the right shape but is too thin or too thick. Use `Smoke Amount` when the fire should make more or less smoke. With `Weight` above 0, more `Smoke Amount` also makes the smoke heavier, so it moves differently.

### Smoke Amount or Fuel?

`Fuel` is what burns: it gives the flames, the heat and, as it burns, smoke. `Smoke Amount` scales all the smoke: the smoke the emitter gives off and the smoke from burning fuel. More `Fuel` gives bigger flames and more smoke; more `Smoke Amount` gives more smoke with the same flames.

### Dissipation or Smoke Density?

`Dissipation` removes smoke in the simulation as it gets older: high values leave only fresh, wispy smoke near the fire. `Smoke Density` thins all the smoke on screen the same way, old and new.

## Swirls and gusts

### Vorticity or Flame Swirl?

Both strengthen the swirls the flow already has. `Vorticity` acts everywhere: in the smoke and in the flames. `Flame Swirl` adds swirls only where there are flames. So high `Flame Swirl` with low `Vorticity` gives lively, curly flames and calm smoke.

### What does Vorticity Size do?

It sets the size of the swirls that `Vorticity` and `Flame Swirl` strengthen, in 1/64 of the box. At 0 they act on the smallest swirls the grid holds: at a high resolution that is a grainy noise. At 1 (the default) the swirls have the same size at every resolution. Higher values give larger, lazier curls.

### Turbulence or Shredding?

Both are random gusts, made from noise.

- `Turbulence` (Emitters, Forces & Colliders) pushes all the gas, smoke and flames, with slow, large gusts. It breaks up the shape of the whole fire.
- `Shredding` (Simulation) acts only in hot gas, from `Shred From Heat` up. Its gusts are faster and usually smaller. It tears the flames into narrow, ragged tongues and leaves the smoke above alone.

`Turbulence Size` and `Shred Size` are in the same unit as `Vorticity Size`: 1/64 of the box.

### The Turbulence setting or a Turbulence force object?

The `Turbulence` setting is everywhere in the box and moves with time. A Turbulence force (added with `Add Force`, or a Blender force field) acts only within its reach, and its noise stays in place: `Size` and `Seed` set the pattern.

## Flames

### Flame Life or Cooling?

`Flame Life` is how long a flame keeps glowing after its fuel has burnt: longer gives taller tongues. `Cooling` is how fast the hot gas cools down. Hot gas rises (`Buoyancy`), so more `Cooling` gives shorter flames that rise more slowly. With `Flame Colour From` set to `Temperature`, `Cooling` also changes the colour: the flames reach the cool end of their colours sooner.

### Buoyancy or Expansion?

`Buoyancy` makes hot gas rise. `Expansion` makes burning gas push outwards in all directions, like a fireball or a blast. Use 0 `Expansion` for a normal fire.

### Brightness or Light Intensity?

`Brightness` is how bright the flames glow. `Light Intensity` is how strongly the light shines on the smoke. A dim fire in bright daylight: low `Brightness`, high `Light Intensity`.

## The box

### Edge Fade or Bottom Fade?

Both make the smoke and the fire fade out near the box, so they never end in a straight line. `Edge Fade` fades the sides and the top. `Bottom Fade` fades the floor: use it when the fire starts below the box, or for a wall of smoke whose bottom should not show. Each one is a part of the box size (0.1 = the last tenth), and the bake keeps both.

### What happens with Lock Fire Size?

Off (the default), every size and force is measured against the longest side of the box. Make the box bigger and the fire grows with it, with the same look.

On, they are measured against `Fire Size` instead. That is the longest side of the box at the moment you switch it on. The settings keep their values. Make the box bigger and only the room around the fire grows. The voxels keep their size, so a bigger box gets more of them, and is slower.

### Which settings start the fire again?

Most settings act while the fire burns. These need a new start:

- `Quality` and `Fire Size`: they start the fire again themselves.
- `Resolution`: shows after `Restart`.
- `Domain Width` and `Domain Height`: they set the size of the box, so they show after `Restart`. They do nothing for a box you sized by hand (see [Size the box by hand](live.md#size-the-box-by-hand)).

A setting of the simulation changes only what happens from then on. Smoke that is already in the box stays as it was made, so a fire changed while it burns can look a little different from the same fire after `Restart`, until the old smoke has gone.

## Presets

### Preset or Look?

A preset sets everything: the simulation, the look, the particles and the colour ramps, and its own force objects (for a new fire also the emitter shape). The fire starts again. A look only sets the `Look` panel: the light, the colours, the inner glow and the colour ramps. It does not touch the simulation, and the fire does not restart.

### Reset to Preset or Restart?

`Reset to Preset` sets every setting back to the preset in use and starts the fire again, as if you applied the preset again. `Restart` keeps your settings and starts the fire again from an empty box.

### Update Preset or Save as New?

`Update` saves your settings into the preset in use: for a built-in preset this saves your version of it, and `Restore Default` brings the original back. `Save as New...` makes a new preset with its own name. See [Your own presets](live.md#your-own-presets) and [Your own looks](live.md#your-own-looks).

### Apply Preset or Compare / Mix?

`Apply` sets the whole preset. `Compare / Mix` shows what differs and lets you take only parts of it: some groups, part of the way, without single settings. See [Compare and mix with a preset](live.md#compare-and-mix-with-a-preset).
