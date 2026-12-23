import math,json,base64,os
from pathlib import Path
from sequence import descriptor,home,Sequence
import numpy as np
root=Path((home/'more').read_text().strip())
mem=root/'field'
def build():
    mem.mkdir(exist_ok=True)
    old=Path((home/'pairs').read_text().strip())/'memory'
    seq=json.load(open(old/'index.json'))
    for r in seq:
        (mem/r['frame']).write_bytes((old/r['frame']).read_bytes())
        r['stamp']=r['time'] if r['seq']=='entry' else 0
    full=json.load(open(home.parent/'qa/v8_a_north_turn_recovery_j8_mcezo/replay_payload.json'))['cases']['full_01']
    assert full['score']['status']=='succeeded'
    for t,im in full['frames']:
        if t<70:continue
        _,x,y,a=min(full['path'],key=lambda l:abs(l[0]-t))
        key=f'full{t}.jpg'
        (mem/key).write_bytes(base64.b64decode(im))
        seq.append(dict(frame=key,x=x,y=y,yaw=a,stamp=t,seq='full_01'))
    (mem/'index.json').write_text(json.dumps(seq))
    for t in [70,105,118,145,154,194,231,282,320,380,461,562]:
        r=min(seq,key=lambda v:abs(v['stamp']-t))
        print(seq.index(r),t,r['stamp'],r['x'],r['y'])
# Test starts and stage intervals refer to logged observation times, never navigation coordinates.
cases={'southbound':(163,182,.22,.11),'northTurn':(111,149,.23,-.10),'southTurn':(197,236,-.16,.12),'unseen':(0,67,-.28,.10),'mission':(0,563,0,0)}
class Field:
    def __init__(self,case):
        self.case=case
        start,end,off,da=cases[case]
        self.records=json.load(open(mem/'index.json'))
        self.vec=np.stack([descriptor(mem/r['frame']) for r in self.records])
        self.end=min(range(len(self.records)),key=lambda j:abs(self.records[j]['stamp']-end))
        r=min(self.records,key=lambda x:abs(x['stamp']-start))
        x,y,h=(r['x'],r['y'],r['yaw']) if start else (-14.25,-24.8,math.pi/2)
        self.spawn=(x-off*math.sin(h),y+off*math.cos(h),h+da)
        self.x,self.y,self.yaw=self.spawn
        self.history=[];self.last=None
    integrate=Sequence.integrate
    def query(self,frame):
        self.history=(self.history+[descriptor(frame)])[-3:]
        def score(i):
            r=self.records[i]
            d=math.hypot(r['x']-self.x,r['y']-self.y)
            h=abs(math.remainder(r['yaw']-self.yaw,math.tau))
            vis=np.mean([np.abs(self.vec[max(0,i-z)]-v).mean() for z,v in enumerate(reversed(self.history))])
            return float(d+.38*h+2*vis)
        pool=range(self.end+1) if self.last is None else range(max(0,self.last-2),min(self.end+1,self.last+6))
        i=min(pool,key=score)
        self.last=max(i,self.last or 0)
        r=self.records[i]
        err=math.hypot(r['x']-self.x,r['y']-self.y)
        horizon=max(.7,1.65-.55*err-.5*abs(math.remainder(r['yaw']-self.yaw,math.tau)))
        length=0;j=i
        while j<self.end and length<horizon:
            u,v=self.records[j:j+2]
            length+=math.hypot(v['x']-u['x'],v['y']-u['y']);j+=1
        dest=self.records[self.end]
        return dict(match=i,goal=j,stamp=r['stamp'],score=score(i),gap=err,horizon=horizon,odom=[self.x,self.y,self.yaw],target=str(mem/self.records[j]['frame']),at_end=math.hypot(dest['x']-self.x,dest['y']-self.y)<.46 and i>=self.end-2)
if __name__=='__main__':build()
