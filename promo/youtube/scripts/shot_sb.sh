#!/bin/sh
# shot_sb.sh OUT.png : sidebar crop of a fresh screenshot
H=~/.agents/skills/blender-headless/scripts
sleep 0.8; $H/agent_shot.py /tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt/full.png >/dev/null 2>&1
python3 -c "
from PIL import Image; Image.open('/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad/yt/full.png').crop((1540,330,1920,1040)).save('$1')"
