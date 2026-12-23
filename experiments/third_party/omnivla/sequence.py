import json,math
from pathlib import Path
import numpy as np
from PIL import Image
home=Path('/workspace/nav-platform/data/omnivla')
bank=Path((home/'pairs').read_text().strip())/'memory'
def descriptor(frame):
    with Image.open(frame) as im:return np.asarray(im.convert('RGB').resize((24,14)),dtype=float)/255
class Sequence:
    def __init__(self):
        self.records=json.loads((bank/'index.json').read_text())
        self.vec=np.stack([descriptor(bank/r['frame']) for r in self.records])
        self.history=[]
        self.last=0
        self.x,self.y,self.yaw=-14.25,-24.8,math.pi/2
    def integrate(self,v,w,dt):
        self.x+=v*dt*math.cos(self.yaw+w*dt/2)
        self.y+=v*dt*math.sin(self.yaw+w*dt/2)
        self.yaw+=w*dt
    def query(self,frame):
        seq=self.records
        self.history=(self.history+[descriptor(frame)])[-3:]
        def score(i):
            r=seq[i]
            d=math.hypot(r['x']-self.x,r['y']-self.y)
            h=abs(math.remainder(r['yaw']-self.yaw,math.tau))
            sim=np.mean([np.abs(self.vec[max(0,i-k)]-v).mean() for k,v in enumerate(reversed(self.history))])
            return d+.38*h+2*sim
        i=min(range(max(0,self.last-2),min(len(seq),self.last+6)),key=score)
        self.last=max(i,self.last)
        r=seq[i];err=math.hypot(r['x']-self.x,r['y']-self.y)
        horizon=max(.7,1.65-.55*err-.5*abs(math.remainder(r['yaw']-self.yaw,math.tau)))
        length=0;j=i
        while j+1<len(seq) and length<horizon:
            length+=math.hypot(seq[j+1]['x']-seq[j]['x'],seq[j+1]['y']-seq[j]['y'])
            j+=1
        return dict(match=i,goal=j,gap=err,horizon=horizon,odom=[self.x,self.y,self.yaw],target=str(bank/seq[j]['frame']),at_end=i>=len(seq)-2)
