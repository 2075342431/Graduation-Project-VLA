from features import *
from reloc import Reloc
s=Reloc('mission')
p=root/'cloud/mission'
err=[];last=None;tests=[]
for j,r in enumerate(map(json.loads,open(p/'trace.jsonl'))):
    x,y,h=r['match']['odom']
    if last:
        angle=r['yaw']-h
        dx=(x-last[0])*math.cos(angle)-(y-last[1])*math.sin(angle)
        dy=(y-last[1])*math.cos(angle)+(x-last[0])*math.sin(angle)
        u+=dx;v+=dy;s.x+=dx;s.y+=dy
    else:u,v=s.x,s.y
    last=x,y,h;s.yaw=r['yaw']
    if j%50==20:s.last=min(s.end,r['match']['match']+12);tests.append(None)
    extra=s.update(distance(p/r['frame']))
    m=Field.query(s,p/r['frame'])
    if j%50>=20 and tests and tests[-1]==None and abs(s.last-r['match']['match'])<3:tests[-1]=j%50-20
    err.append([math.hypot(a-r['x'],b-r['y']) for a,b in [(x,y),(u,v),(s.x,s.y)]])
print(json.dumps(dict(mean=np.mean(err,axis=0).tolist(),last=err[-1],reset_steps=tests)))
