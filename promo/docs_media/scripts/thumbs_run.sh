#!/bin/bash
# thumbs_run.sh OUTDIR "KEYS" [steps] [suffix] [over-dict]
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad; export BL_AGENT_PORT=9881
mkdir -p "$1"
cat > $SP/thumbs_job.py <<P
import os
os.environ.update(TF_THUMBS_OUT="$1", TF_THUMBS_ONLY="$2", TF_THUMBS_STEPS="$3", TF_THUMBS_SUFFIX="$4", TF_THUMBS_OVER=r'''$5''')
exec(open("/home/bartosz/Projekty/sloppy_fire/promo/make_thumbs.py").read())
P
$SP/run.sh $SP/thumbs_job.py THUMB
