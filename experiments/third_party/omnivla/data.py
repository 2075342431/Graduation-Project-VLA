import math,random,json
from pathlib import Path
def dataset(folder):
    samples=[]
    old=Path('../qa/v21_47kEFx')
    groups={}
    for p in [folder/'A',old/'A',old/'B']:
        for line in (p/'results.jsonl').read_text().splitlines():
            r=json.loads(line)
            if r['status']=='success':groups.setdefault(('new' if p.parent==folder else 'old',r['mode']),[]).append((p/r['id'],r))
    rng=random.Random(387)
    for (src,mode),items in groups.items():
        rng.shuffle(items)
        for i,(p,r) in enumerate(items):
            val=i<max(1,round(len(items)*.2))
            steps=[json.loads(l) for l in open(p/'steps.jsonl')]
            frames=[json.loads(l)['step'] for l in open(p/'frames.jsonl')]
            def pose(k):
                x,y,_,u,v,w,z=steps[k-1]['audit_pose']
                return x,y,math.atan2(2*(z*w+u*v),1-2*(v*v+w*w))
            cand=[k for k in frames if k>=60 and k+96<=len(steps)]
            for j,k in enumerate(sorted(rng.sample(cand,min(len(cand),12 if src=='new' else 1)))):
                x,y,a=pose(k)
                labels=[]
                for h in range(1,9):
                    u,v,b=pose(k+h*12)
                    labels.append([10*((u-x)*math.cos(a)+(v-y)*math.sin(a)),10*((v-y)*math.cos(a)-(u-x)*math.sin(a)),math.cos(b-a),math.sin(b-a)])
                angle=math.atan2(labels[-1][1],labels[-1][0])
                cmd=('Steer left' if angle>.105 else 'Steer right' if angle<-.105 else 'Drive forward')
                cmd+=dict(bypass=' to go around the tractor and approach the first row',entry=' to enter the orchard row',turn=' across the open dirt area',follow=' along the row',exit=' out of the row',recover=' to return to the center of the row')[mode]
                m=next((t for t in frames if t>=k+96),frames[-1])
                samples.append(dict(episode=str(p),val=val,mode=mode,current=str(p/f'{k}_front.jpg'),target=str(p/f'{m}_front.jpg'),cmd=cmd,labels=labels,lang=(j+i)%2==0))
    return samples
