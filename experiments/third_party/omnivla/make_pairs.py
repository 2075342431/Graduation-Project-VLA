import json,math
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
p=Path(open('pairs').read().strip())
cases=list(map(json.loads,open(p/'A/results.jsonl')))
labels=[]
def pose(s):
    x,y,_,u,v,w,z=s['audit_pose']
    return x,y,math.atan2(2*(w*z+u*v),1-2*(v*v+w*w))
for case in cases:
    if case['status']!='success':continue
    folder=p/'A'/case['id']
    steps=list(map(json.loads,open(folder/'steps.jsonl')))
    assert not any(s['contacts'] for s in steps)
    g=case['group']
    current=p/'A'/cases[g*5]['id']/'60_front.jpg'
    src=folder/'60_front.jpg'
    delta=np.abs(np.asarray(Image.open(src),float)-np.asarray(Image.open(current),float)).mean()
    start=pose(steps[59])
    assert math.dist(start[:2],case['spawn'][:2])<.04
    assert abs(math.remainder(start[2]-case['spawn'][2],math.tau))<.04
    x,y,a=start
    wp=[]
    for k in range(1,9):
        u,v,b=pose(steps[59+12*k])
        wp.append([10*((u-x)*math.cos(a)+(v-y)*math.sin(a)),10*((v-y)*math.cos(a)-(u-x)*math.sin(a)),math.cos(b-a),math.sin(b-a)])
    labels.append(dict(id=case['id'],skill=case['mode'],group=g,split=['train','train','val','test'][g],current=str(current),source=str(src),pixel_mae=delta,target=str(folder/f"{(case['frames']-1)*30}_front.jpg"),wp=wp,expert_cmd=steps[80]['command'],start=start))
assert len(labels)==20 and len(set(x['current'] for x in labels))==4
(p/'balanced.jsonl').write_text(''.join(json.dumps(l)+'\n' for l in labels))
print(Counter(l['skill'] for l in labels),max(l['pixel_mae'] for l in labels))

import shutil
(p/'views').mkdir(exist_ok=True)
for r in labels:
    for k in ('current','target'):
        shutil.copy(r[k],p/'views'/(r['id']+k+'.jpg'))
