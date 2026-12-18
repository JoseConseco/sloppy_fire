#!/bin/bash
# promo_shot.sh NAME STEPS OUT.png
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad; export BL_AGENT_PORT=9881
sed "s|FILE|$SP/ufiles/$1.blend|" $SP/promo_open.py > $SP/po_run.py; $SP/run.sh $SP/po_run.py >/dev/null; sleep 2
sed "s|\"STEPS\"|\"$2\"|" $SP/promo_prep.py > $SP/pp_run.py; $SP/run.sh $SP/pp_run.py PR; sleep 2; F=$($SP/run.sh $SP/promo_meas.py "PR frame"); echo "$F"
for i in 1 2 3; do ~/.agents/skills/blender-headless/scripts/agent_shot.py $SP/full_$1.png >/dev/null 2>&1 && break; sleep 1; done
set -- $1 $2 $3 $(echo "$F" | awk '{print $3,$4,$5,$6}')
python3 -c "
from PIL import Image; im=Image.open('$SP/full_$1.png'); x,y,w,h=$4,$5,$6,$7; im.crop((x,y,x+w,y+h)).save('$3'); print('saved', im.size, (x,y,w,h))"
