"""Bounded causal context and time-indexed action chunks for Ranger."""
import json
import math
from pathlib import Path
import numpy as np

VIEWS=('front','left','right','rear')

def history(n, budget=8):
    if n<1 or budget<0:
        raise ValueError('invalid history')
    old=list(range(n-1))
    if len(old)>budget:
        old=np.linspace(0,n-2,budget,dtype=int).tolist()
    return old+[n-1]

def context(frames, instruction, goal=None):
    slots=[]
    for i in history(len(frames)):
        f=frames[i]
        step=f['step']
        if f['lidar'] is not None and f['lidar']>step:
            raise ValueError('future lidar')
        slots.append(dict(step=step,images=[f'{step}_{v}.jpg' for v in VIEWS]))
    return dict(instruction=instruction,relative_goal=goal,history=slots)

class ActionChunk:
    """One [v,w] per interval. Replanning/stop cancels the remainder."""
    def __init__(self, actions, start, ticks):
        a=np.asarray(actions,dtype=float)
        if a.ndim!=2 or a.shape[1]!=2 or not 1<=len(a)<=4 or not np.isfinite(a).all() or ticks<1:
            raise ValueError('invalid action chunk')
        self.actions,self.start,self.ticks=a,start,ticks
        self.reason=None

    def command(self, step, interrupt=None):
        if interrupt:
            self.reason=interrupt
        i=(step-self.start)//self.ticks
        if i>=len(self.actions):
            self.reason=self.reason or 'finished'
        if self.reason or i<0:
            return (0.,0.)
        return tuple(self.actions[i])

def records(path):
    with path.open() as f:
        return [json.loads(l) for l in f]

def build(directory, instruction, source='unknown', start_s=0):
    root=Path(directory)
    frames=records(root/'frames.jsonl')
    steps=records(root/'steps.jsonl')
    dt=steps[0]['time']
    ticks=round(.25/dt)
    if ticks<1 or not math.isclose(ticks*dt,.25,abs_tol=1e-6):
        raise ValueError('unsupported physics rate')
    if any(s['step']!=i+1 for i,s in enumerate(steps)) or any(a['step']>=b['step'] for a,b in zip(frames,frames[1:])):
        raise ValueError('non-contiguous physics or unordered frames')
    decisions=[]
    for i,f in enumerate(frames):
        k=f['step']
        if k*dt<start_s or k>=len(steps):continue
        if f['lidar'] is None or not (root/f"lidar_{f['lidar']}.npy").exists():
            raise ValueError('missing cloud')
        state=context(frames[:i+1],instruction)
        if not all((root/name).is_file() for name in state['history'][-1]['images']):
            raise ValueError('incomplete capture')
        actions=[]
        for j in range(4):
            a=k+j*ticks
            if a+ticks>len(steps):break
            window=steps[a:a+ticks]
            if any(s['contacts']!=steps[k-1]['contacts'] for s in window):break
            actions.append(np.mean([s['applied'] for s in window],axis=0).tolist())
        if not actions:continue
        decisions.append(dict(id=len(decisions),episode=root.name,source=source,
            input=state,observation_step=k,cloud_step=f['lidar'],label_start=k+1,
            label_end=k+ticks*len(actions),actions=actions,action_dt=.25,
            mask=[j<len(actions) for j in range(4)],trainable=False))
    if not decisions:raise ValueError('empty episode')
    (root/'decisions.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n' for d in decisions))
    return decisions

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('instruction')
    parser.add_argument('--source',default='unknown')
    parser.add_argument('--start',type=float,default=0)
    args=parser.parse_args()
    print(len(build(args.directory,args.instruction,args.source,args.start)))

class Runner:
    """Policy receives only causal inputs. One decision owns a bounded prefix."""
    def __init__(self, policy, ticks, instruction, sink):
        self.policy,self.ticks,self.instruction,self.sink=policy,ticks,instruction,sink
        self.frames=[]
        self.pending=None
        self.count=0

    def finish(self, step, reason):
        if self.pending is not None:
            self.pending.update(end_step=step,executed_ticks=step-self.pending['step'],reason=reason)
            self.sink(self.pending)
            self.pending=None

    def observe(self, frame, goal=None):
        k=frame['step']
        self.finish(k,'new_observation')
        self.frames.append(frame)
        state=context(self.frames,self.instruction,goal)
        self.chunk=ActionChunk(self.policy(state),k,self.ticks)
        self.pending=dict(id=self.count,step=k,input=state,actions=self.chunk.actions.tolist())
        self.count+=1

    def command(self, step, interrupt=None):
        if self.pending is None:return (0.,0.)
        result=self.chunk.command(step,interrupt)
        if self.chunk.reason:self.finish(step,self.chunk.reason)
        return result
