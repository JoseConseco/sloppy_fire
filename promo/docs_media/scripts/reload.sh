#!/bin/bash
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad; export BL_AGENT_PORT=9881
for i in 1 2 3 4 5; do
  out=$(python3 -I ~/.agents/skills/blender-headless/scripts/agent_exec.py --file $SP/gpu/p_init.py 2>&1)
  echo "$out" | grep -q "presets" && { echo "$out" | grep -E "ENABLE ERROR" ; echo reloaded; exit 0; }
  sleep 2
done; echo "RELOAD FAILED"; echo "$out" | tail -3
