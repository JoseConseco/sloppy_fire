# YouTube: Sloppy Fire intro

Video: ~/Wideo/sloppy_fire_intro.mp4 (1920 x 1080, 30 fps, 8:16, not in git). Subtitles: sloppy_fire_intro.srt.

## Title

Sloppy Fire: real-time GPU fire, smoke and explosions for Blender (free extension)

## Description

Sloppy Fire is a free Blender extension that simulates fire, smoke, explosions, magic effects, clouds and liquids live on the GPU, right in the viewport. Pick one of 117 presets, change any setting while it plays, then bake it to OpenVDB and render it in Cycles or EEVEE.

Docs (with a short video for every feature): https://joseconseco.github.io/sloppy_fire/
Install (Blender 5.2+): Edit > Preferences > Get Extensions > Repositories > + > Add Remote Repository, and paste
https://joseconseco.github.io/slop_forge/index.json
Source and releases: https://github.com/JoseConseco/sloppy_fire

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
