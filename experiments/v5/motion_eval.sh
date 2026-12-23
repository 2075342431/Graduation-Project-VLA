#!/bin/bash
set -eo pipefail
cd /workspace/nav-platform
root=$PWD/data/qa/mapless_v5_1223
(source data/qa/v49_joint_1222/env.sh;export PYTHONPATH="$PWD:$PYTHONPATH";python experiments/v5/motion.py) >"$root/motion.log" 2>&1
mkdir -p "$root/proprio"
cp "$root"/gru/{encode,policy,short,lane,shared,batch,feedback,prepare,phrases}.py "$root"/gru/{env,run,evaluate}.sh experiments/v5/server.py "$root/proprio"
cd "$root/proprio"
ln -sfn ../gru/scenes scenes
sed -i '/for j in range(721):/i\        window=[]
/if j:s,f,p,r=step(v,w)/a\            if j:window.append(list(s[4:6]))
s/list(s\[4:6\]),j\/60/[list(s[4:6]),window],j\/60/
/Path(.temp.).write_text/a\                    window=[]
' short.py
sed -i 's/\[vb,wz\],j\/60/[[vb,wz],[z[4:6] for z in trace[-30:]] if j else []],j\/60/' lane.py
export MOTION=1
bash evaluate.sh D >sim.log 2>&1
