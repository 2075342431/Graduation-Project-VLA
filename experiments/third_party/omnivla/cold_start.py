"""Replay-based cold retrieval in a known field, isolated from the steering loop."""
import math,json
from pathlib import Path
from PIL import Image
import numpy as np
root=Path.home()/'桌面/nav-vla/回放/多起点记忆与四行验收'
def feat(p):
    with Image.open(p) as im:return np.asarray(im.convert('RGB').resize((24,14)),float)/255
mem=json.loads((root/'field/index.json').read_text())
vec=np.stack([feat(root/'field'/r['frame']) for r in mem])
xy=np.array([[r['x'],r['y']] for r in mem])
yaw=np.array([r['yaw'] for r in mem])
output={}
for f in root.glob('base/*/trace.jsonl'):
    rows=list(map(json.loads,f.read_text().splitlines()))
    scores=[]
    for r in rows:
        vis=np.abs(vec-feat(f.parent/r['frame'])).mean(axis=(1,2,3))
        m=r['match']
        x,y,a=m['odom']
        cost=np.linalg.norm(xy-[x,y],axis=1)+.38*np.abs(np.angle(np.exp(1j*(yaw-a))))
        j=m['match']
        ds=np.linalg.norm(xy-[r['x'],r['y']],axis=1)
        diff=np.abs(np.angle(np.exp(1j*(yaw-r['yaw']))))
        ok=(ds<=1)&(diff<=math.pi/4)
        scores.append([int(ok[vis.argmin()]),int(ok[cost.argmin()]),int(ok[(cost+2*vis).argmin()]),int(ok[j]),int(ok.any()),int(ds[j]-ds.min()<=.25)])
    output[f.parent.name]=[len(rows),*np.sum(scores,axis=0).tolist()]
print(output)
(root/'retrieval.json').write_text(json.dumps(output))
