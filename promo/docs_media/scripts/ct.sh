#!/bin/bash
# ct.sh OUTDIR 'variants json'   (the user's file is reopened before each variant)
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad; export BL_AGENT_PORT=9881
python3 - "$2" > $SP/ct_vars.txt <<'P'
import json, sys
for v in json.loads(sys.argv[1]): print(json.dumps([v]))
P
while IFS= read -r one; do
  $SP/run.sh $SP/open.py >/dev/null
  cat > $SP/ct_run.py <<P
import os
os.environ.update(CT_OUT="$1", CT_DUMP="", CT_RES="${CT_RES:-384}")
os.environ["CT_VARIANTS"] = r'''$one'''
exec(open("$SP/gpu/camtest.py").read())
P
  $SP/run.sh $SP/ct_run.py "CT done"
done < $SP/ct_vars.txt
