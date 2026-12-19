#!/bin/bash
# Cloud preset pictures in the maintainer's cloud scene: see cloud_thumbs.py. Needs the nested session (BL_AGENT_PORT) with a COPY of
# the scene open. Usage: cloud_thumbs.sh [OUT_DIR] [KEY ...]   (no keys: every Clouds preset)
set -e
H=~/.agents/skills/blender-headless/scripts
T=$(cd "$(dirname "$0")" && pwd)/cloud_thumbs.py
OUT=${1:-}; shift || true
KEYS=${*:-CUMULUS CRISP_CUMULUS ERODED_CLOUD CUMULONIMBUS THUNDERHEAD STRATUS CIRRUS FOG_BANK STORM_FRONT CONTRAIL BILLOW_FOG}
ENV="import os; [os.environ.pop(k, None) for k in ('TF_KEY', 'TF_SHOT', 'TF_THUMBS_OUT')]"
[ -n "$OUT" ] && ENV="$ENV; os.environ['TF_THUMBS_OUT'] = '$OUT'"
python3 -I $H/agent_exec.py "$ENV; exec(open('$T').read())"
sleep 1
for k in $KEYS; do
    python3 -I $H/agent_exec.py "$ENV; os.environ['TF_KEY'] = '$k'; exec(open('$T').read())"
    sleep 2
    python3 -I $H/agent_exec.py "$ENV; os.environ['TF_SHOT'] = '$k'; exec(open('$T').read())"
done
