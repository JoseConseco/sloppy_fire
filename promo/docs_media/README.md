# Docs media: scenes and recording scripts

The scenes and scripts used for the docs and landing page videos (December 2026), so they can be re-recorded or reused
(for example for a YouTube introduction). This folder is not part of the extension zip (`/promo/` is excluded in the manifest).

All recordings were made in a private nested Blender session (blender-headless skill, `scripts/ns_hd.sh start`, port 9881),
window 1920 x 1052. The scripts still contain absolute paths of the temporary folder they were written in: adjust them.
Frames are taken one simulation step at a time (1/24 s), so the fire plays at real speed whatever the GPU speed.
Loops: record 0.5 s more than needed and cross-fade the last 0.5 s into the first.

| Media | Scene | How |
|---|---|---|
| `docs/video/tf_overview.mp4` (Overview, 10 s loop) | `scenes/nice_suzanne.blend` (Rocket Engine, Jet Follows Rotation) | 150 steps warm-up, view shifted so the flame fills the viewport: `scripts/suz_warm.py`, `scripts/suz_view.py` (DX 2.4, DY 0.3, DIST 16.5), frames with `scripts/rec_loop.py` |
| `landing/media/live_fire.*` (Live GPU Fire top, 7.5 s loop) | `scenes/live_fire_suzanne.blend` (nice_fire with Suzanne instead of the cube, Fuel 1.0) | one unrecorded lap, then two circles of radius 0.7 m in 180 frames: `scripts/rec_circ.py` |
| `docs/video/getting_started.mp4` (narrated) | `scenes/getting_started.blend` | `scripts/voiceover/gs_setup.py`, `view.py`, `reset.py`, then `rec_gs.py` (qwen3_tts, the maintainer's cloned voice, lines in `script.txt`) |
| `docs/video/tf_looks.mp4` (Look presets, 23 s) | `scenes/nice_suzanne.blend` | viewport maximised, sidebar widened to 482 px, Simulation and Emitters panels collapsed, `use_mouse_continuous = False`, tooltips off: `scripts/rec_looks.py` (clicks every look, then Flame Color hue and Brightness drags) |
| `docs/video/tf_dye.mp4` (Smoke colour per emitter, 5 s) | `scenes/dye_spheres.blend` (three spheres under `Pivot`, Smoke Plume, smoke density 1.2, vorticity 1) | saturated dye colours, `Light` 15% further out; `Pivot` eases from 1/4 to 2x the old speed (2 turns in 72 frames), 48 warm-up steps: `scripts/rec_dye2.py` |
| `docs/video/tf_lights.mp4` (Scene Lights off / on, 3 s loop) | built by `scripts/lights_setup.py` (Smoke Plume on a 1 m cube, blue and orange 60 W point lamps 1.3 m out under `LampPivot`) | every step shot with Scene Lights off and on; 84 frames, the last 12 cross-faded into the first: `scripts/rec_lights.py` |
| `docs/video/tf_fields.mp4` (4-up loop) | `scenes/nice_fire.blend` | one Blender field at a time near the fire (Wind 1.5 from -X, Vortex 1.5, Turbulence 4 size 0.5), `shot.sh` view `(80, 28)`, dist 2.2; frames with `scripts/rec_plain.py`, composed with `site/make_doc_images.py` helpers |
| `docs/video/tf_particles.mp4` (Particles panel, kinds picked one by one) | `scenes/nice_fire.blend` | maximised viewport, sidebar widened, only `Particles` open (`scripts/p_setup.py`, `p_view.py`, `p_dark.py`: dark background, 72 warm-up steps); real clicks in the menu, the sim steps every frame: `scripts/rec_particles.py` |
| `landing/media/live_flamethrower.*`, `live_clouds.*` | `scenes/flamethrower.blend`, `scenes/nice_clouds.blend` | the maintainer's own files, recorded from their camera / viewport |
| `landing/media/live_smoke.*` (gallery, 1568 x 932, 5.5 s loop) | `scenes/wall_for_demo_vid.blend` (the maintainer's file, its own view; the Soft Wispy Smoke preset) | 1920 x 1080 session, 130 frames simulated first, status text removed, 156 frames with `scripts/banner/rec.py`, `scripts/clips/loop_enc.py DIR OUT 132 24 2,26,1570,957` (the whole 3D viewport) for the frames, then h264 crf 24 and VP9 crf 36 at full size |
| `landing/media/inferno.*` (header, 1920 x 1080, 6 s loop) | `scenes/inferno_wall7.blend` (the Clean Fire preset; recorded at resolution 512: at 256 a voxel covers ~10 screen pixels and the fire looks soft) | 2560 x 1440 session `scripts/banner/ns_qhd.sh`, `prep.py` (viewport maximised, overlays off, camera view), camera zoom so the camera frame is 2496 x 1404 (`m.py` measures it), 120 warm-up steps, 156 frames with `rec.py`, then `enc.py DIR OUT 144 12 32,4,2528,1408` (mp4 re-encoded at crf 27, webm at crf 37) |

Screenshots for the remaining docs pictures: `site/make_doc_images.py RAW_DIR` (raw window screenshots, see each function's docstring).
| `docs/files/exploding_sphere.blend`, `docs/img/gn_explode_nodes.jpg`, `docs/img/gn_explode_attrs.jpg` | new file (`read_homefile`), then `scripts/gn_explode_scene.py` | frames and layout: `scripts/gn_explode_frames.py`, `gn_explode_frames2.py`, `gn_explode_layout.py`; saved with `save_as_mainfile(copy=True, compress=True)` at frame 1 |
| `docs/video/tf_solid.mp4`, `tf_bursts.mp4`, `tf_expansion.mp4`, `tf_preset_forces.mp4` (Cigarette Smoke, Cook-Off, Cumulus Cloud, Fire Tornado + Magic Portal) | any scene: the setup removes all but Light / Camera and starts the preset | `scripts/clips/clip.sh KEY CAT STEPS N OUT RX RZ DM LIFT` (dark viewport background, view from the box), then `scripts/clips/loop_enc.py DIR OUT LOOP FADE CROP [--noloop]`; the 2-up is composed in Python (crops in the commit) |
| `docs/video/tf_loop.mp4` (Seamless Loop) | Bonfire via `clip.sh` setup | `scripts/clips/bake_loop.py` (scene 1-148, Custom Range 101-148, Loop Blend 12), `range.py`, then `rec_n.py DIR 144 --baked` (baked playback 3 times) |
| `docs/img/tf_panels.jpg`, `tf_picker.jpg` | `scenes/nice_fire.blend` | `scripts/clips/pan_setup.py`, sidebar dragged to ~370 px, one panel opened at a time by clicks; `site/make_doc_images.py` crops |
