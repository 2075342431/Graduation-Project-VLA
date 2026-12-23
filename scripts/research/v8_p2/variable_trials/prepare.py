import json,hashlib,itertools,sys
from pathlib import Path
out=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else out.parent/'P0训练框架/数据/suite'
def read(name):return json.loads((src/name).read_bytes())
def require(ok):
    if not ok:raise ValueError("测试集或隔离规则已变化")
d,v,lock,policy=map(read,['D.json','V.json','lock.json','prior_access.json'])
layout=lock['panels']['D']['layout']
require(layout not in lock['training_layouts']+[lock['panels']['V']['layout']])
require(policy['final']=='D' and policy['selection']=='V' and policy['training_layouts']==['A','B'])
require(all(policy[k] is False for k in ('allow_weight_updates','allow_cross_episode_memory_writes','allow_test_expert_actions')))
lanes=['lane_%02d'%i for i in range(1,6)]
def validate(rows):
    require(len(rows)==len({x['id'] for x in rows})==280)
    require(all(x['layout']=='D' and x['split']=='held_out' and x['base_layout_id']==layout for x in rows))
    for key in ['id','scene_id','base_layout_id']:
        require(not {x[key] for x in v}.intersection(x[key] for x in rows))
    require({(x['lane'],x['direction'],x['skill'],x['case_family']) for x in rows}==set(itertools.product(lanes,['forward','reverse'],['open','entry','parking','recovery'],['center','right','left','yaw_right','yaw_left','both_right','both_left'])))
validate(d)
for change in [dict(split='train'),dict(id=d[1]['id']),dict(lane='lane_00')]:
    try:validate([dict(d[0],**change)]+d[1:])
    except ValueError:continue
    raise RuntimeError('negative control failed')
manifest=dict(status='sealed_no_execution',requires_parent_training_audit=True,policy=policy,sha256={k:hashlib.sha256((src/k).read_bytes()).hexdigest() for k in ['D.json','V.json','lock.json','prior_access.json']},groups={l:[x['id'] for x in d if x['lane']==l] for l in lanes},pilot=[x['id'] for x in d if x['skill']=='entry' and x['case_family']=='center'])
target=out/'P3封存清单.json'
if target.exists():require(json.loads(target.read_bytes())==manifest)
else:target.write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print(len(d),len(manifest['pilot']))
