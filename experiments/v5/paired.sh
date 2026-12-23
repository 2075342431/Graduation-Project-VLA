#!/bin/bash
set -eo pipefail
umask 022
cd /workspace/nav-platform
base=$PWD/data/qa/mapless_v5_1223
out=$(python3 scripts/new_experiment_dir.py v51_pairs_)
echo "$out"
cp "$base"/{gru,motion}.pt "$out"
mkdir "$out/paired"
cp "$base"/proprio/{encode,policy,shared,feedback,prepare,lane}.py "$base"/proprio/{run,evaluate,env}.sh experiments/v5/server.py "$out/paired"
ln -s "$(readlink -f "$base/proprio/scenes")" "$out/paired/scenes"
cd "$out/paired"
(source env.sh; python -m vla.mapless.distance)
sed -i 's/ROS_DOMAIN_ID=109/ROS_DOMAIN_ID=111/' run.sh
echo 'from lane import collect' > batch.py
python3 - <<'PY'
from pathlib import Path
p=Path('lane.py')
s=p.read_text().replace('def plan(scene):','def original(scene):')
pos=s.index('def collect(')
s=s[:pos]+'''from vla_distance_prompt import instruction as prompt
def plan(scene):
 for i,row in enumerate(list(original(scene))[:2]):
  for k,n in enumerate((2,4,6)):
   x,y,h=row['spawn']
   goal=[x,y+math.sin(h)*n,h]
   yield dict(row,id='D%02d'%(1+3*i+k),line=[[x,y],goal[:2]],goal=goal,phrase=prompt(i,n))
'''+s[pos:]
s=s.replace("lang=instruction(job['skill'],job['ang'])","lang=job['phrase']").replace('==12:', '==6:')
assert 'lang=job' in s and '[[vb,wz]' in s
p.write_text(s)
PY
sed -n '/^def instruction/,/^$/p' /workspace/nav-platform/vla/mapless/distance.py >vla_distance_prompt.py
export MOTION=1 PAIRED=1
bash evaluate.sh D >sim.log 2>&1
test "$(find . -name 'D??3.json'|wc -l)" -eq 6
