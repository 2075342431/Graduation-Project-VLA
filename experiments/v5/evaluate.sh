#!/bin/bash
set -eo pipefail
cd /workspace/nav-platform
base=$PWD/data/qa/v410_1222/opt
dest=$PWD/data/qa/mapless_v5_1223
for mode in frame gru;do
  d="$dest/$mode"
  mkdir -p "$d"
  cp "$base"/{encode,policy,short,lane,shared,batch,feedback,prepare,phrases}.py "$base"/{env,run,evaluate}.sh experiments/v5/server.py "$d/"
  (
    cd "$d"
    ln -sfn "$base/scenes" scenes
    echo 'export PYTHONPATH="/workspace/nav-platform:$PYTHONPATH"' >>env.sh
    sed -i 's/ROS_DOMAIN_ID=107/ROS_DOMAIN_ID=109/' run.sh
    sed -i 's/states\[-1\],j\/60/list(s[4:6]),j\/60/' short.py
    sed -i "s/jobs=list(plan(scene))/jobs=list(plan(scene))[:12]/;s/==52:/==12:/; /remain=length_cmd/d; s/\[vb,wz,math.remainder(h-origin\[2\],math.tau),max(-.5,min(2.,remain))\]/[vb,wz]/" lane.py
    grep -Fq '[uid,lang,[vb,wz],j/60' lane.py
    grep -Fq 'list(s[4:6]),j/60' short.py
    bash evaluate.sh D >>sim.log 2>&1
    test $(ls D??3.json|wc -l) -eq 12
    test $(ls Ds??.npz|wc -l) -eq 8
  )
done
