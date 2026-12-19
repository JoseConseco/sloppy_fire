#!/bin/bash
# clip.sh KEY CAT STEPS N OUT RX RZ DM LIFT : preset fire, STEPS warm-up steps, then N recorded steps -> frames in $SP/clips/OUT
SP=/tmp/claude-1000/-home-bartosz--config-blender-scripts-addons-TurboFireMaker/105c0c04-3bcd-4064-b5eb-d64e5c18c3d5/scratchpad
sed -e "s/CAT/'$2'/; s/KEY/'$1'/; s/STEPS/$3/; s/RX/$6/; s/RZ/$7/; s/DM/$8/; s/LIFT/$9/" $SP/clips/setup_t.py > $SP/clips/setup_$5.py
$SP/run.sh $SP/clips/setup_$5.py "NP|rror"
sleep 1.5
rm -rf $SP/clips/$5; python3 -I $SP/clips/rec_n.py $SP/clips/$5 $4 | tail -1
