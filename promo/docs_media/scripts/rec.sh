#!/bin/bash
# rec.sh NAME 'CFG python dict' FRAMES
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad; export BL_AGENT_PORT=9881
OUT=$SP/rec/$1; rm -rf $OUT; mkdir -p $OUT
python3 - "$2" <<'P'
import sys
SP="/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad"
for n in ("rec_prep", "rec_setup"):
    open(f"{SP}/{n}_run.py", "w").write(open(f"{SP}/{n}.py").read().replace("CFG_JSON", sys.argv[1]))
P
$SP/run.sh $SP/rec_prep_run.py >/dev/null; sleep 3
$SP/run.sh $SP/rec_setup_run.py RS; sleep 2
for ((f=0; f<$3; f+=24)); do
  e=$((f+24 < $3 ? f+24 : $3))
  sed "s|FRAMES_ARGS|$f, $e, \"$OUT\", ${4:-1}|" $SP/rec_frames.py > $SP/rec_frames_run.py
  $SP/run.sh $SP/rec_frames_run.py RF
done
ls $OUT | wc -l
