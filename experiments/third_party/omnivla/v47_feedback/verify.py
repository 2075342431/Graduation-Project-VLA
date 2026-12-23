"""用物理闭环记录重算状态，不将历史成功标志传给状态判定。"""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from feedback import Feedback


def lane(file):
    a = json.loads(file.read_text())
    tracker = Feedback(file.stem, a['skill'])
    predictions = {j: (d, p) for j,d,p in a['frames']}
    for j, row in enumerate(a['trace']):
        t,x,y,h,v,w,cte,left,yaw,progress,f,u,z = row
        if j in predictions:
            front, pred = predictions[j]
        end = j == len(a['trace'])-1
        result = tracker.observe(t,v,w, command=(u,z), prediction=pred,
            risk=front<.35, contact=f>.01, deviation=cte,
            goal_ok=left<=.30 and abs(yaw)<=15,
            failure='boundary' if abs(cte)>1.25 else 'timeout' if t>=38 else None,
            terminal=end)
    return result, a['status']


def short(file):
    a = np.load(file)
    k = int(file.stem[-1])
    tracker = Feedback(file.stem, ['left','right','straight','stop'][k])
    sign = [1,-1,0,0][k]
    for j,row in enumerate(a['track']):
        t,x,y,h,v,w,d,yaw,f,u,z = map(float,row)
        goal = (abs(yaw-sign*np.pi/2)<.22 and .6<d<2.6 if sign else
                abs(yaw)<.15 and abs(d-(1.5 if k==2 else 0))<.22)
        # 历史数据只保存了全向扫描，保守检测全向近障。
        risk = bool(a['scan'][min(j//30,len(a['scan'])-1)].min()<.35)
        result = tracker.observe(t,v,w, command=(u,z), risk=risk,
            contact=f>.01, goal_ok=goal, terminal=j==len(a['track'])-1)
    return result, str(a['status'])


if __name__=='__main__':
    for group,pattern,fn,n in [('v45_joint_1222','C??3.json',lane,60),
                               ('v46_lang_1222','C??.npz',short,16)]:
        counts = Counter()
        for file in sorted((Path('..')/group).glob(pattern)):
            row, expected = fn(file)
            json.dumps(row,allow_nan=False)
            counts[row['status']] += 1
            if row['execution']['skill_completed'] != (expected=='success'):
                raise AssertionError((file,expected,row['status']))
            if file.stem in ('C113','C33'):
                print(row)
        print(group,counts)
        assert sum(counts.values())==n
