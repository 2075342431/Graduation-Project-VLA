from expert import Batch as Base
import math,json
from pathlib import Path
class Batch(Base):
    def __init__(self,path,scene,dt):
        self.root=Path(path);self.root.mkdir()
        self.i=-1;self.dt=dt;self.done=True;self.tasks=[]
        for group,(x,y,a) in enumerate([(-8,-13,0),(-4,-12,0),(1,-13,math.pi),(-7,-12,math.pi)]):
            sign=1 if a==0 else -1
            for mode,dx,dy in [('left',2.4,2.5),('right',2.4,-2.5),('straight',3.5,0),('stop',0,0),('recover',3.4,.75*(-1)**group)]:
                points=[[x+sign*dx,y+sign*dy]]
                if mode=='recover':points.insert(0,[x+sign*1.55,y+sign*dy])
                self.tasks.append(dict(mode=mode,group=group,spawn=[x,y,a],goal=points[-1],points=points,scene=scene['scene_id']))
        (self.root/'tasks.json').write_text(json.dumps(self.tasks))
    def control(self,k,pose):
        if self.task['mode']=='stop':return 0.,0.
        if (k-self.base)*self.dt<1.1:self.idx=0;return 0.,0.
        return super().control(k,pose)
    def record(self,*args):
        super().record(*args)
        if self.task['mode']=='stop' and self.done=='success' and (args[0]-self.base)*self.dt<3.2:self.done=False
