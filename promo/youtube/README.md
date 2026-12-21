# YouTube: Sloppy Fire intro

Video: ~/Wideo/sloppy_fire_intro.mp4 (1920 x 1080, 30 fps, 8:16, not in git). Subtitles: sloppy_fire_intro.srt.

## Title

Sloppy Fire: real-time GPU fire, smoke and explosions for Blender (free extension)

## Description

(YouTube does not allow angle brackets: use → in paths.)

Sloppy Fire is a free Blender extension that simulates fire, smoke, explosions, magic effects, clouds and liquids live on the GPU, right in the viewport. Pick one of 119 presets, change any setting while it plays, then bake it to OpenVDB and render it in Cycles or EEVEE.

Made by AI. Why you should not use it: https://joseconseco.github.io/slop_forge/#why

Website: https://joseconseco.github.io/sloppy_fire/
Docs (a short video for every feature): https://joseconseco.github.io/sloppy_fire/docs/
Sample scene (wall of fire): https://joseconseco.github.io/sloppy_fire/docs/files/smoke_wall.blend
Source and releases: https://github.com/JoseConseco/sloppy_fire
Wish for the next free clone, or help make them: https://github.com/JoseConseco/slop_forge/discussions

Install (Blender 5.2+): Edit → Preferences → Get Extensions → Repositories → + → Add Remote Repository, paste
https://joseconseco.github.io/slop_forge/index.json
then search for Sloppy Fire and click Install. Or drag the install button from https://joseconseco.github.io/slop_forge/ into Blender.

Chapters:
0:00 Intro
0:37 Install
1:10 Your first fire
2:09 The presets
3:38 Simulation settings
4:44 Emitters, forces and colliders
5:33 Look
6:23 Particles
6:58 Geometry Nodes
7:24 Bake and render
8:04 Outro

## Re-making it

The scripts in scripts/ record each chapter in the agent's private nested Blender session (stop motion: one input step + one screenshot per frame, voice: qwen3_tts with the maintainer's cloned voice) and `assemble.py` joins them. They were written for a scratchpad folder: the paths in them need updating before a re-run.

## Second version (published 2026-12-21: https://youtu.be/xOOOF1NtMdo)

Video: ~/Wideo/sloppy_fire_intro_v3.mp4 (1920 x 1080, 30 fps, 8:41, not in git). Subtitles: sloppy_fire_intro_v2.srt. Same title and description, with these chapters.
It shows the merged Add Fire / Apply Preset button, which is newer than release 0.5.1. Scripts: scripts/v2/ (see its README).

0:00 Intro
0:28 Install
0:38 Your first fire
1:39 The presets
2:58 Simulation settings
5:07 Emitters, forces and colliders
5:56 Look
6:46 Particles
7:21 Geometry Nodes
7:47 Bake and render
8:27 Outro
