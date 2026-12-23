import base64,math,json,shutil
from pathlib import Path
base=Path(open('pairs').read().strip())
p=base/'memory'
p.mkdir(exist_ok=True)
q=Path(open('experts').read().strip())/'A/A000'
steps=list(map(json.loads,open(q/'steps.jsonl')))
items=[]
def add(name,t,x,y,a,data):
    key=f'{name}-{t}.jpg'
    (p/key).write_bytes(data)
    items.append(dict(frame=key,seq=name,time=t,x=x,y=y,yaw=a))
for f in map(json.loads,open(q/'frames.jsonl')):
    k=f['step']
    x,y,_,u,v,w,z=steps[k-1]['audit_pose']
    if k>=60:add('bypass',k/60,x,y,math.atan2(2*(z*w+u*v),1-2*(v*v+w*w)),(q/f'{k}_front.jpg').read_bytes())
r=json.load(open('../qa/v8_a_garage_patrol_northbarn_5bfyobyb/replay_payload.json'))['cases']['current_01']
for t,im in r['frames']:
    _,x,y,a=min(r['path'],key=lambda v:abs(v[0]-t))
    if -14.6<y<-3:add('entry',t,x,y,a,base64.b64decode(im))
(p/'index.json').write_text(json.dumps(items))
print(len(items),items[-1])
