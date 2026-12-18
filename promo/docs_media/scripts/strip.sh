#!/bin/bash
# strip.sh PRESET 'json' [shape] [steps]
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad
export BL_AGENT_PORT=9881
python3 -I ~/.agents/skills/blender-headless/scripts/agent_exec.py --file /dev/stdin <<P 2>&1 | grep -E "STRIP|rror"
import os
os.environ.update(TF_P="$1", TF_O='${2:-{\}}', TF_SHAPE="${3:-}", TF_STEPS="${4:-24,60,120}", TF_OUT="$SP/strip_$1.png")
if not os.environ["TF_SHAPE"]: del os.environ["TF_SHAPE"]
exec(open("$SP/gpu/strip.py").read())
P
