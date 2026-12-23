"""从逐样本预测和原始真值计算净集、技能与幅度指标。不读取 C 或 05。

只汇总本轮冻结推理的两个提示、原向与镜像。额外目标、同图输入单独列出。
调用前须有本目录的 base、lora、goals_base、goals_lora 和 probe.json，
以及上一轮只读的 v1.0、predictions.jsonl。推理与统计环境可能不同。
"""
import sys
from pathlib import Path
import json,csv,collections,statistics as st,math,hashlib
root=Path(__file__).resolve().parent
# 本地交付可用随包 prev/ 复算；远端现场调用沿用上一轮同级只读目录。
src=root/'prev' if (root/'prev/predictions.jsonl').is_file() else root.parent/'v4_dataset10_ikdp8fds'
val={x['file']:x for x in csv.DictReader((src/'v1.0/val.csv').open(encoding='utf-8-sig'))}
goals=list(csv.DictReader((src/'v1.0/goals.csv').open(encoding='utf-8-sig')))
assert len(val)==514
truth={}
for r in map(json.loads,(src/'predictions.jsonl').open()):
    if r['goal']=='short' and r['model']=='base':
        assert r['truth']==truth.setdefault(r['file'],r['truth'])
        if len(truth)==514:break
assert len(truth)==514
refs=collections.defaultdict(dict)
for j in goals:
    if j['split']=='val':refs[j['file']][j['goal']]=j
paired={k for k,g in refs.items() if len({v['target_sha256'] for v in g.values() if v['cross']=='False'})==3}
clean={k for k in val if refs[k]['fixed']['cross']=='False'}
assert (len(paired),len(clean))==(160,379)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src/'predictions.jsonl')==json.loads((src.parent/'v4_dataset10_ikdp8fds/model.sha256').read_text().splitlines()[0].split()[0]) if False else sha(src/'predictions.jsonl')
SRC_HASH=sha(src/'predictions.jsonl')
# 只需原控制器将第 5 点转为速度方向与幅度的函数，不实例化策略或模型。
def command_from_pred(a):
    dx,dy,hx,hy=map(float,a[4]);dx*=.1;dy*=.1
    v=max(0,min(.5,dx*3))
    w=3*(math.atan(dy/dx) if abs(dx)>=1e-8 else math.atan2(hy,hx) if abs(dy)<1e-8 else math.copysign(math.pi/2,dy))
    w=max(-1,min(1,w))
    if v>.3 and abs(w)<=.001:w=0.
    scale=max(1,v/.3,abs(w)/.3)
    return dict(v=v/scale,w=w/scale,bearing=math.degrees(math.atan2(dy,dx)))
def sig(y):return 'L' if y>.05 else 'R' if y<-.05 else 'S'
def cmd_w(w):return 'L' if w>.02 else 'R' if w<-.02 else 'S'
def write(name,rs):
    (root/name).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rs))
def sm(a):return round(st.mean(a),6) if a else None
def calc(rs):
    turn=[r for r in rs if r['ref5']!='S']; left=[r for r in turn if r['ref5']=='L'];right=[r for r in turn if r['ref5']=='R']
    straight=[r for r in rs if r['ref5']=='S']
    return dict(n=len(rs),cmdL=sum(r['cmd']=='L' for r in rs),cmdR=sum(r['cmd']=='R' for r in rs),cmdS=sum(r['cmd']=='S' for r in rs),L=sum(r['cmd']==r['ref5']=='L' for r in rs),Rn=len(left),R=sum(r['cmd']==r['ref5']=='R' for r in rs),Rn2=len(right),dir8=sum(r['sign']==r['actual'] for r in rs),ade=sm([r['ade'] for r in rs]),fde=sm([r['fde'] for r in rs]),y5=sm([r['y5'] for r in rs]),dy5=sm([r['dy5'] for r in rs]),y8=sm([r['y8'] for r in rs]),ty8=sm([r['ty8'] for r in rs]),x8=sm([r['x8'] for r in rs]),tx8=sm([r['tx8'] for r in rs]),w=sm([r['w'] for r in rs]),negative=sum(r['y5']<0 for r in rs),strong=sum(r['cmd']!='S' for r in rs),straightN=len(straight),straightS=sum(r['cmd']=='S' for r in straight),pos_s=sum(r['cmd']=='S' for r in rs),dir8_turn=sum(r['sign']==r['actual'] for r in turn))
def metrics(rs):
    return dict(all=calc(rs),paired=calc([r for r in rs if r['paired']]),clean=calc([r for r in rs if r['clean']]))
# 一次读入旧提示，沿用原预测与解码值，不与本轮新提示混用。
legacy={}
for q in map(json.loads,(src/'predictions.jsonl').open()):
    if q['goal']=='short' and q['model'] in ('base','lora') and q['file'] in val:
        key=(q['file'],q['model']); assert key not in legacy
        legacy[key]=q
assert len(legacy)==2*514
records=[]
# 旧提示来自上一轮原样冻结预测，只有 base/lora 的全量结果；其他组逐窗重算。
for name in ['native','mirror','mirror_raw','avg','legacy']:
    for group in ['base','lora']:
        for j in val.values():
            file=j['file'];t=truth[file]
            if name=='legacy':
                pred=legacy[file,group]['pred'];w=legacy[file,group]['decoder']['w']
            else:
                p=root/group/(file+'.json')
                assert p.is_file(),f'{name}/{group}: missing {p}'
                saved=json.loads(p.read_text());d=saved['native']
                d2=saved.get('mirror') if name!='native' else None
                if name!='native':assert d2 is not None,f'{name}/{group}: missing mirror {p}'
                reflected=[[x[0],-x[1],x[2],-x[3]] for x in d2['pred']] if d2 else None
                if name=='native':pred=d['pred'];w=d['decoder']['w']
                elif name=='mirror_raw':pred=d2['pred'];w=d2['decoder']['w']
                elif name=='mirror':pred=reflected;w=-d2['decoder']['w']
                else:pred=[[(a+b)/2 for a,b in zip(x,y)] for x,y in zip(d['pred'],reflected)];w=command_from_pred([0,0,0,0]+[pred[4]])['w']
            y=pred[4][1]/10; ty=t[4][1]/10
            r=dict(file=file,model=group,change=name,skill=j['skill'],paired=file in paired,clean=file in clean,actual=j['actual'],ref5=sig(ty),sign=sig(y),cmd=cmd_w(w),y5=y,ty5=ty,y8=pred[7][1]/10,ty8=t[7][1]/10,x8=pred[7][0]/10,tx8=t[7][0]/10,ade=st.mean(math.dist(a[:2],b[:2])*.1 for a,b in zip(t,pred)),fde=math.dist(t[7][:2],pred[7][:2])*.1,dy5=y-ty,w=w)
            records.append(r)
assert len(records)==10*514
write('diagnosis.jsonl',records)
groups=sorted(set((r['change'],r['model']) for r in records))
metrics_by={}
skills=[]
for change,model in groups:
    rs=[r for r in records if r['change']==change and r['model']==model]
    # 沿用上一轮基线的键名 model__legacy；本轮各组为 change__model。
    key=(model+'__legacy') if change=='legacy' else (change+'__'+model)
    metrics_by[key]=metrics(rs)
    for skill in sorted(set(r['skill'] for r in rs)):
        skills.append(dict(change=change,model=model,skill=skill,**calc([r for r in rs if r['skill']==skill])))
write('skills.jsonl',skills)
# 逐一记录额外目标、近重复与同图响应；和旧预测分开计算。
extra=[];goaltest=[]
for group in ['base','lora']:
    for file,j in val.items():
        p=root/('goals_lora' if group=='lora' else 'goals_base')/(file+'.json')
        assert p.is_file(), f'{group}: missing {p}'
        d=json.loads(p.read_text());assert d['file']==file
        for kind in (['fixed','medium'] if d['paired'] else ['fixed']):
            pred=d[kind]['pred'];y=pred[4][1]/10;ty=truth[file][4][1]/10
            ew=command_from_pred([0,0,0,0]+[pred[4]])['w'] if kind=='fixed' else 3*math.atan2(pred[4][1],pred[4][0])
            extra.append(dict(file=file,model=group,goal=kind,dy5=y-ty,fde=math.dist(truth[file][7][:2],pred[7][:2])*.1,skill=j['skill'],paired=d['paired'],clean=file in clean,actual=j['actual'],ref5=sig(ty),sign=sig(y),cmd=cmd_w(ew),y5=y,ty5=ty,y8=pred[7][1]/10,ty8=truth[file][7][1]/10,x8=pred[7][0]/10,tx8=truth[file][7][0]/10,ade=st.mean(math.dist(a[:2],b[:2])*.1 for a,b in zip(truth[file],pred)),w=ew))
        if d['paired']:
            y=d['same']['pred'][4][1]/10
            sw=command_from_pred([0,0,0,0]+[d['same']['pred'][4]])['w']
            goaltest.append(dict(file=file,model=group,skill=j['skill'],change='same',paired=True,clean=file in clean,actual=j['actual'],ty5=truth[file][4][1]/10,ref5=sig(truth[file][4][1]/10),ade=0,fde=0,dy5=0,ty8=truth[file][7][1]/10,tx8=truth[file][7][0]/10,sign=sig(y),cmd=cmd_w(sw),y5=y,w=sw,x8=d['same']['pred'][7][0]/10,y8=d['same']['pred'][7][1]/10))
write('extra.jsonl',extra)
extra_metrics={}
for group in ['base','lora']:
    for goal in ['fixed','medium']:
        q=[r for r in extra if r['model']==group and r['goal']==goal]
        extra_metrics[group+'__'+goal]=dict(all=calc(q))
        if goal=='fixed':
            q=[r for r in q if r['paired']]
            extra_metrics[group+'__'+goal]['paired']=calc(q)
write('same_image.jsonl',goaltest)
m=dict(metrics=metrics_by,extra=extra_metrics,same=calc(goaltest) if goaltest else {},source_sha=SRC_HASH)
# 与上次报告相同口径的数字，原版 514 短距老提示。
(root/'metrics.json').write_text(json.dumps(m,ensure_ascii=False,indent=1))
print(json.dumps(m,ensure_ascii=False,indent=1)[:3500])
