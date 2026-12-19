# Tests

Two small scripts. Run them from the repo root.

## check_static.py

Needs only `python3`, no Blender.

    python3 tests/check_static.py

It checks that:
- every `.py` file in the root, `promo/` and `site/` has valid syntax;
- every preset in `live_presets.py` has a `thumbs/<KEY>.png`, and every thumbnail has a preset;
- the "N presets" number in `docs/live.md`, `docs/index.md` and `landing/index.html` is the real count.

It prints one line per check and exits with a non-zero code if something fails.

## smoke_presets.py

Runs inside a running Blender that has a GPU and a window (not `--background`).
Open it in the Text Editor and press Run Script, or send it through the MCP socket.

For each preset it clears the scene, picks the preset, starts the fire with nothing
selected, runs 10 frames, and checks that the density, temperature, fuel and flame
grid has no NaN/inf and is not all zero (a preset that is still empty gets 20 more
frames). It prints `PASS KEY` or `FAIL KEY reason`, then `SMOKE n_pass / n_total`.

Set `ONLY = ["CAMPFIRE"]` at the top of the file to test only some presets.
Warning: it deletes every object in the scene except "Light" and "Camera".
