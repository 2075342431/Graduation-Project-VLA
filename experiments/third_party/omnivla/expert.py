from research.v2.batch21 import Batch as Base
import math,json,random
from pathlib import Path

class Batch(Base):
 def __init__(self,path,scene,dt):
    self.root=Path(path);self.root.mkdir()
    self.i=-1;self.dt=dt;self.done=True;self.tasks=[]
    rng=random.Random(218)
    for i in range(12):
        side=(-1)**i
        def add(mode,start,points):
            self.tasks.append(dict(mode=mode,spawn=start,points=points,goal=points[-1],scene=scene['scene_id']))
        add('bypass',[-14.25+rng.uniform(-.28,.28),-24.7,rng.uniform(1.35,1.75)],[[-14.25,-21.9],[-12.5,-20.1],[-10,-19.8],[-9.25,-17.3],[-9.25,-14.6]])
        x=-6+rng.uniform(-1,1)
        add('turn',[x,-13,rng.uniform(-.2,.2)],[[x+1.2,-13],[x+2.9,-13+side*1.4],[x+3,-13+side*4.6]])
        x=scene['navigation']['tasks'][(i//2)%5]['centerline'][0][0]
        add('entry',[x+side*rng.uniform(1,2.6),-11.2,math.pi/2+side*math.radians(15+5*(i//2))],[[x,-8.2],[x,-4]])
    (self.root/'tasks.json').write_text(json.dumps(self.tasks))
 def control(self,k,pose):
    if (k-self.base)*self.dt<.8:self.idx=0;return 0.,0.
    x,y=pose[:2];a=math.atan2(2*(pose[6]*pose[5]+pose[3]*pose[4]),1-2*(pose[4]**2+pose[5]**2))
    pts=self.task['points']
    while self.idx<len(pts)-1 and math.dist([x,y],pts[self.idx])<1.15:self.idx+=1
    u,v=pts[self.idx];d=math.hypot(u-x,v-y)
    h=math.remainder(math.atan2(v-y,u-x)-a,math.tau)
    speed=min(.55,.9*d) if d>.21 else 0.
    return speed,max(-speed,min(speed,1.35*h))
 def record(self,k,v,w,va,wa,pose,contacts,lv,av):
    n=k-self.base
    self.capture.step(n,v,w,va,wa,pose,contacts-self.c0)
    if n*self.dt<1:return
    self.hold=self.hold+1 if math.dist(pose[:2],self.task['goal'])<.32 and math.hypot(*lv[:2])<.055 else 0
    self.done='contact' if contacts!=self.c0 else 'success' if self.hold*self.dt>=.6 else 'timeout' if n*self.dt>=32 else False
 def finish(self,n):
    self.capture.log.close()
    row=dict(self.task,id=self.capture.root.name,status=self.done,frames=self.frame_count)
    with (self.root/'results.jsonl').open('a') as f:print(json.dumps(row),file=f)
    print(row['id'],row['mode'],self.done,flush=True)
