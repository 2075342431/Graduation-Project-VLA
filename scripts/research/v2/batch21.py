import math,json,random,shutil
from pathlib import Path
from research.v2.recorder import Capture
from research.v2.decisions import build

def generate(scene,layout):
    rng=random.Random(21000+ord(layout))
    tasks=[]
    for j in range(10):
        for i,row in enumerate(scene['navigation']['tasks']):
            for sign in [1,-1]:
                (x,a),(_,b)=row['centerline']
                yaw=sign*math.pi/2
                mode=['recover','entry','follow','recover','exit'][j%5]
                off=rng.uniform(.25,.49) if mode=='recover' else rng.uniform(.01,.23)
                off*=rng.choice([-1,1])
                angle=rng.uniform(7,19) if mode=='recover' else rng.uniform(0,9)
                angle*=rng.choice([-1,1])
                dist=rng.uniform(3.6,5.6)
                start=rng.uniform(a+6,b-6)
                if mode=='entry':start=(a if sign>0 else b)-sign*rng.uniform(1.2,2.35)
                if mode=='exit':start=(b if sign>0 else a)-sign*(dist-1.2)
                end=start+sign*dist
                action=dict(entry='驶入',exit='驶出',follow='沿行直行',recover='纠正偏航并回到行中')[mode]
                text=f"第{i+1}行，向{'北' if sign>0 else '南'}{action}，前进约{dist:.1f}米后停稳。"
                tasks.append(dict(layout=layout,scene=scene['scene_id'],lane=i+1,mode=mode,
                    offset=off,angle=angle,spawn=[x+off,start,yaw+math.radians(angle)],goal=[x,end,yaw],instruction=text))
    for k in range(0,len(tasks),10):
        block=tasks[k:k+10];rng.shuffle(block);tasks[k:k+10]=block
    return tasks

class Batch:
    def __init__(self,path,scene,dt):
        self.root=Path(path)
        self.root.mkdir(exist_ok=False)
        self.tasks=generate(scene,self.root.name)
        (self.root/'tasks.json').write_text(json.dumps(self.tasks,ensure_ascii=False))
        self.i=-1;self.dt=dt;self.done=True

    def begin(self,k,contacts):
        self.i+=1
        if self.i>=len(self.tasks):return False
        if shutil.disk_usage(self.root).free<10*1024**3:raise RuntimeError('disk reserve')
        self.task=self.tasks[self.i]
        self.capture=Capture(self.root/f'{self.root.name}{self.i:03}',self.dt)
        self.base=k;self.c0=contacts;self.hold=0;self.done=False
        self.frame_count=0
        return True

    def control(self,k,pose):
        if (k-self.base)*self.dt<.8:return 0.,0.
        x,y,yaw=self.task['goal']
        px,py=pose[:2]
        self.err=float(px-x)
        self.heading=math.remainder(yaw-math.atan2(2*(pose[6]*pose[5]+pose[3]*pose[4]),1-2*(pose[4]**2+pose[5]**2)),math.tau)
        remain=(y-py)*math.sin(yaw)
        v=min(.47,max(0.,.95*(remain-.07))) if remain>.14 else 0.
        w=1.5*self.heading+1.05*self.err*math.sin(yaw)
        return float(v),float(max(-v,min(v,w)))

    def record(self,k,v,w,va,wa,pose,contacts,lv,av):
        n=k-self.base
        self.capture.step(n,v,w,va,wa,pose,contacts-self.c0)
        if n*self.dt<1:return
        x,y,yaw=self.task['goal']
        dist=math.hypot(x-pose[0],y-pose[1])
        stopped=math.hypot(*lv[:2])<.055 and abs(av[2])<.10
        self.hold=self.hold+1 if stopped and dist<.32 and abs(self.heading)<math.radians(12) and abs(self.err)<.17 else 0
        status='contact' if contacts!=self.c0 else 'offtrack' if abs(self.err)>.76 else 'success' if self.hold*self.dt>=1 else 'timeout' if n*self.dt>=19 else None
        if status:self.done=status

    def finish(self,n):
        self.capture.log.close()
        root=self.capture.root
        rows=[]
        if self.done=='success':
            rows=build(root,self.task['instruction'],'geometric_expert',.99)
            steps=[json.loads(l) for l in (root/'steps.jsonl').open()]
            for d in rows:
                x,y,h=self.task['goal']
                p=steps[d['observation_step']-1]['audit_pose']
                a=math.atan2(2*(p[6]*p[5]+p[3]*p[4]),1-2*(p[4]**2+p[5]**2))
                dx,dy=x-p[0],y-p[1]
                d['input']['relative_goal']=[dx*math.cos(a)+dy*math.sin(a),dy*math.cos(a)-dx*math.sin(a),math.remainder(h-a,math.tau)]
                d['trainable']=True
                d['goal_source']='sim_pose_privileged'
                d['stop']=all(abs(v)<.001 and abs(w)<.001 for v,w in d['actions'])
            (root/'decisions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        record=dict(self.task,id=root.name,status=self.done,frames=self.frame_count,samples=len(rows),duration=n*self.dt,
                    final_offset=self.err,final_heading=math.degrees(self.heading))
        with (self.root/'results.jsonl').open('a') as f:print(json.dumps(record,ensure_ascii=False),file=f)
        print('V21',root.name,self.done,len(rows),flush=True)
