from recall import names,encode,bank,records,qa
from vision import call
from PIL import Image,ImageDraw
import json,io,base64,collections
from pathlib import Path
work=Path('/workspace/nav-platform/data/omnivla')
out=Path((work/'experts').read_text().strip())
train={str((work/s["episode"]).resolve()) for s in json.load(open(out/'split.json')) if not s['val']}
def retrieve(phase,state):
    pool={}
    if phase==0:
        for line in open(out/'A/results.jsonl'):
            r=json.loads(line)
            p=out/'A'/r['id']
            if r['mode']=='bypass' and str(p) in train:
                for frac in [.35,.55,.85]:
                    k=int(frac*r['frames'])*30
                    pool[f'{r["id"]}-{k}']=(p/f'{k}_front.jpg').read_bytes()
                break
    if phase==5:
        for row in bank:
            if row['name']=='北侧谷仓':
                for v in row['views'][:5]:pool[v['case']+str(v['t'])]=base64.b64decode(v['image'])
    else:
        i=max(1,phase)
        for mode in (['entry'] if not phase else ['entry','follow','exit']):
            for r in records:
                p=qa/'v21_47kEFx/A'/r['id']
                if r['layout']=='A' and str(p) in train and r['mode']==mode and r['lane']==i and r['spawn'][2]*(-1)**(i+1)>0:
                    k=30 if mode=='entry' else (r['frames']-2)*30
                    pool[mode+'-'+r['id']]=(p/f'{k}_front.jpg').read_bytes()
                    break
    if len(state)>=2 and state[-1]['id']==state[-2]['id'] and state[-1]['progress']!='tracking' and len(pool)>1:
        pool.pop(state[-1]['id'],None)
    return list(pool.items())
class Reviewer:
 def __init__(self):
    self.state=[];self.phase=-1
 def __call__(self,phase,history,frame,previous):
    if phase!=self.phase:self.state=[];self.phase=phase
    pool=retrieve(phase,self.state)
    assert pool
    images=[]
    for i,(_,b) in enumerate(pool):
        im=Image.open(io.BytesIO(b)).convert('RGB');im.thumbnail((400,300))
        d=ImageDraw.Draw(im);d.rectangle((0,0,92,23),fill='white');d.text((4,4),f'MEMORY {i}',fill='black')
        f=io.BytesIO();im.save(f,'JPEG');images.append(encode(f.getvalue()))
    prompt=f"""你是果园车的任务决策层。任务{names}，当前阶段{names[phase]}。最近决策{self.state[-3:]}。前{len(pool)}张图为无序参考记忆，图上MEMORY编号从0开始，随后{len(history)}张为历史实拍，最后一张为当前实拍。上次指令{previous}。看实拍变化核对进展，不能把参考图当现状。拖拉机是障碍。绕过后要寻找最左侧两侧都有树的完整果行，不能沿横向土路一直走。选择展示下一目标的图。巡完一行需先跨过入口，沿行时标为tracking，亲眼见到另一端并驶出才标exit。出库接近1号行时切勿把横向开阔路误当果行，若看不到两侧平行果树需重新观察并选择转向。仅真正对准首行入口才结束出库，巡行必须有入行、持续穿行、到另一端的历史证据。完成当行才advance，最后停靠北侧绿墙白窗谷仓。不能确认通行则stop。JSON返回target整数编号，verified布尔，progress取approach、entry、tracking、exit、lost、parked，reason中文视觉依据，action取continue、advance、stop，instruction给模型的英文短指令，明确一个方向。"""
    rejected=[]
    for _ in range(2):
        event=call(prompt,images+history+[encode(frame)])
        a=event['answer'];k=a.get('target')
        if type(k)==int and 0<=k<len(pool):break
        rejected.append(event['request_id'])
    event['raw']=a.copy()
    good=type(k)==int and 0<=k<len(pool) and a.get('verified') is True
    if not good:k=0;a['action']='stop';event['gate']='invalid_reference'
    prog=a.get('progress','lost')
    self.state.append(dict(id=pool[k][0],progress=prog))
    seq=[x['progress'] for x in self.state]
    if a['action']=='advance':
        ok=(phase==0 and prog=='entry') or (1<=phase<=4 and prog=='exit' and 'entry' in seq and seq[seq.index('entry'):].count('tracking')>=2) or (phase==5 and prog=='parked')
        if not ok:a['action']='stop';event['gate']='unverified_transition' 
    if seq[-3:]==['lost']*3 or seq[-16:]==['approach']*16:
        a['action']='stop';event['gate']='progress_unconfirmed'
    event.update(rejected=rejected,candidates=[n for n,_ in pool],selected=pool[k][0] if good else None,phase=phase)
    return event,pool[k][1]
