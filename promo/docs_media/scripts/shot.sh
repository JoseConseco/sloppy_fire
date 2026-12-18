#!/bin/bash
# shot.sh OUT.png 'CFG dict' [FILE to open first]   -> state, wait, screenshot of the window
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad; export BL_AGENT_PORT=9881
python3 - "$2" <<'P'
import sys
SP="/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad"
open(f"{SP}/docs/shot_run.py", "w").write(open(f"{SP}/docs/shot.py").read().replace("CFG_JSON", sys.argv[1]))
P
if [ -n "$3" ]; then sed "s|FILEX|$3|" $SP/docs/open.py > $SP/docs/open_run.py; $SP/run.sh $SP/docs/open_run.py; sleep 3; fi
$SP/run.sh $SP/docs/shot_run.py SH; sleep 2
~/.agents/skills/blender-headless/scripts/agent_shot.py "$1" >/dev/null 2>&1 && echo "saved $1"
