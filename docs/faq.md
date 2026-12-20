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

Use `Fuel` when the fire itself should be bigger or smaller. Use `Smoke Amount` for a clean or a smoky fire of the same size.

### Dissipation or Smoke Density?

`Dissipation` removes smoke in the simulation as it gets older: high values leave only fresh, wispy smoke near the fire. `Smoke Density` thins all the smoke on screen the same way, old and new.

Use `Dissipation` when the smoke should not pile up, or should end in thin wisps higher up. Use `Smoke Density` when it has the right shape and only looks too thick.

## Swirls and gusts

### Vorticity or Flame Swirl?

Both strengthen the swirls the flow already has. `Vorticity` acts everywhere: in the smoke and in the flames. `Flame Swirl` adds swirls only where there are flames. So high `Flame Swirl` with low `Vorticity` gives lively, curly flames and calm smoke.

Use `Flame Swirl` when the flames look stiff. Use `Vorticity` when the smoke should curl too, or for smoke without flames.

### What does Vorticity Size do?

It sets the size of the swirls that `Vorticity` and `Flame Swirl` strengthen, in 1/64 of the box. At 0 they act on the smallest swirls the grid holds: at a high resolution that is a grainy noise. At 1 (the default) the swirls have the same size at every resolution. Higher values give larger, lazier curls.

Raise it when `Vorticity` makes the smoke noisy or grainy instead of curly. Lower it for fine, busy detail.

### Turbulence or Shredding?

Both are random gusts, made from noise.

- `Turbulence` (Emitters, Forces & Colliders) pushes all the gas, smoke and flames, with slow, large gusts. It breaks up the shape of the whole fire.
- `Shredding` (Simulation) acts only in hot gas, from `Shred From Heat` up. Its gusts are faster and usually smaller. It tears the flames into narrow, ragged tongues and leaves the smoke above alone.

Use `Turbulence` when the whole fire should wave and flicker in moving air. Use `Shredding` when the flames are too smooth and blobby and should break into tongues, with calm smoke above.

`Turbulence Size` and `Shred Size` are in the same unit as `Vorticity Size`: 1/64 of the box.

### The Turbulence setting or a Turbulence force object?

The `Turbulence` setting is everywhere in the box and moves with time. A Turbulence force (added with `Add Force`, or a Blender force field) acts only within its reach, and its noise stays in place: `Size` and `Seed` set the pattern.

Use the setting for moving air everywhere. Use a force to disturb one place, for example the smoke above a chimney, or for a pattern that stays the same in every take.

## Flames

### Flame Life or Cooling?

`Flame Life` is how long a flame keeps glowing after its fuel has burnt: longer gives taller tongues. `Cooling` is how fast the hot gas cools down. Hot gas rises (`Buoyancy`), so more `Cooling` gives shorter flames that rise more slowly. With `Flame Colour From` set to `Temperature`, `Cooling` also changes the colour: the flames reach the cool end of their colours sooner.

Use `Flame Life` for taller or shorter flames with the same rise. Use `Cooling` when the hot gas should also rise less and turn colour sooner, as in a small, calm fire.

### Buoyancy or Expansion?

`Buoyancy` makes hot gas rise. `Expansion` makes burning gas push outwards in all directions, like a fireball or a blast. Use `Buoyancy` for every fire that rises. Add `Expansion` only for fireballs, blasts and puffs that should swell; use 0 for a normal fire.

### Brightness or Light Intensity?

`Brightness` is how bright the flames glow. `Light Intensity` is how strongly the light shines on the smoke. Use `Brightness` when the flames are too dull or burn out to white. Use `Light Intensity` when the smoke is too dark or too flat. A dim fire in bright daylight: low `Brightness`, high `Light Intensity`.

## The box

### What happens with Lock Fire Size?

Off (the default), every size and force is measured against the longest side of the box. Make the box bigger and the fire grows with it, with the same look.

On, they are measured against `Fire Size` instead. That is the longest side of the box at the moment you switch it on. The settings keep their values. Make the box bigger and only the room around the fire grows. The voxels keep their size, so a bigger box gets more of them, and is slower.

Leave it off while you try out a fire. Switch it on when the fire has the right size and you only want more room around it, for example for smoke that should rise higher.
