#!/bin/bash
# tt.sh OUTDIR 'setups json' presets
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad; export BL_AGENT_PORT=9881
cat > $SP/tt_run.py <<P
import os
os.environ.update(TT_OUT="$1", TT_PRESETS="$3")
os.environ["TT_SETUPS"] = r'''$2'''
exec(open("$SP/gpu/thumbtest.py").read())
P
for i in 1 2 3; do
  out=$(python3 -I ~/.agents/skills/blender-headless/scripts/agent_exec.py --file $SP/tt_run.py 2>&1)
  echo "$out" | grep -q "Connection refused" && { sleep 2; continue; }
  echo "$out" | grep -E "TT|rror" | cut -c1-300; exit 0
done
