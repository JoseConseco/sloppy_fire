# Tips

These tips are for the [Mantaflow](panel.md) mode. For the live mode, see [Good to know](live.md#good-to-know).

## Speed

- Start with a low `Resolution` (32 - 64). Raise it for the final render.
- Keep the fire small on screen while you work. The viewport draws faster.

## Cache

The simulation is saved while the timeline plays (the `Replay` cache). `Make Fire` picks the cache folder:

- The `.blend` file is saved: a `turbo_fire_cache` folder next to it.
- The file is not saved yet: the temporary folder of your system.

So save the `.blend` file **before** you click `Make Fire`. Then the cache stays with the project.
`Remove Fire` does not delete the cache folder. Delete it yourself when you do not need it.

## Rendering

- **Cycles** renders the fire best. The flames light the scene.
- **EEVEE** renders it fast. For finer smoke, set `Render Properties > Volumes > Resolution` to `1:4` or `1:2`. This is slower.
- A dark background makes the flames stand out.

## Thin or flat meshes

The emitter gives off fuel from its surface and a short distance around it, so planes and thin meshes burn too.
