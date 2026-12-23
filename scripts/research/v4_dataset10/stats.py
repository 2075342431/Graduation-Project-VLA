"""按固定净集、共同窗口及技能统计冻结模型。"""
from pathlib import Path
import csv,json,math,statistics as st,collections,sys
root=Path(__file__).resolve().parent
def write(name,rows):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def label(v,t=0):return 'L' if v>t else 'R' if v<-t else 'S'
def mean(v):return st.mean(v) if v else None
def metrics(q):
    def avg(k):return mean([r[k] for r in q])
    def num(k,v):return sum(r[k]==v for r in q)
    return dict(n=len(q),episodes=len(set(r['id'] for r in q)),distance=st.median(r['distance'] for r in q),
        ade=avg('ade'),fde=avg('fde'),x8=avg('x8'),tx8=avg('tx8'),y5=avg('y5'),y8=avg('y8'),w=avg('w'),
        neg=sum(r['neg'] for r in q),cmdR=num('sign','R'),cmdL=num('sign','L'),cmdS=num('sign','S'),
        oracleL=num('oracle','L'),oracleR=num('oracle','R'),oracleS=num('oracle','S'),
        correct5=sum(r['sign']==r['ref5'] for r in q if r['ref5']!='S'),turn5=sum(r['ref5']!='S' for r in q),
        wantL=num('ref5','L'),wantR=num('ref5','R'),left=sum(r['sign']==r['ref5']=='L' for r in q),
        right=sum(r['sign']==r['ref5']=='R' for r in q),direction8=avg('correct8'),
        oracle5=sum(r['oracle']==r['ref5'] for r in q if r['ref5']!='S'),
        direct=sum(r['sign']==r['expert'] for r in q if r['expert']!='S'),directN=sum(r['expert']!='S' for r in q),
        agree=sum(r['sign']==r['pred5'] for r in q),bias5=avg('dy5'),bias8=avg('dy8'),
        dev5=avg('abs_y5'),p5Acc=avg('p5Acc'),controlAcc=avg('controlAcc'),
        nearRight=sum(r['w']<-.02 for r in q),nearLeft=sum(r['w']>.02 for r in q))
def main(groups):
    d=collections.defaultdict(dict)
    for row in csv.DictReader((root/'v1.0/goals.csv').open(encoding='utf-8-sig')):
        if row['split']=='val':d[row['file']][row['goal']]=row
    matched={k for k,g in d.items() if len({r['target_sha256'] for r in g.values() if r['cross']=='False'})==3}
    rows=[];detail=[];summary=[];pairs=[]
    assert len(matched)==160
    for group in groups:
        q=[]
        for file,g in d.items():
            for goal,j in g.items():
                o=json.loads((root/group/(file[:-4]+'_'+goal+'.json')).read_text())
                assert all(o[k]==v for k,v in j.items()) and o['model']==group
                t=o['truth'];p=o['pred'];w=o['decoder']['w'];ow=o['oracle']['w']
                assert len(p)==len(t)==8
                dist=[math.dist(x[:2],y[:2])*.1 for x,y in zip(p,t)]
                x5,y5=[v*.1 for v in p[4][:2]]
                ty5=t[4][1]*.1
                ty8=t[7][1]*.1
                y8=p[7][1]*.1
                assert label(ty8,.05)==j['actual']
                r=dict(**j,group=group,paired=file in matched,ade=st.mean(dist),fde=dist[-1],tx8=t[-1][0]*.1,
                    x8=p[-1][0]*.1,x5=x5,y5=y5,y8=y8,ty5=ty5,ty8=ty8,dy5=y5-ty5,dy8=y8-ty8,abs_y5=abs(y5),
                    w=w,oracle_w=ow,sign=label(w),oracle=label(ow),expert=label(float(j['cmd_w']),.02),ref5=label(ty5,.05),
                    pred5=label(y5),neg=sum(pt[1]<0 for pt in p),correct8=int(label(y8,.05)==j['actual']),
                    p5Acc=int(label(y5,.05)==label(ty5,.05)),controlAcc=int(label(w,.02)==label(float(j['cmd_w']),.02)))
                r['distance']=float(j['distance'])
                rows.append(r);q.append(r);detail.append(o)
        short=[r for r in q if r['goal']=='short']
        for goal in ('short','medium','fixed'):
            allg=[r for r in q if r['goal']==goal]
            for kind,sub in [('all',allg),('clean',[r for r in allg if r['cross']=='False']),('paired',[r for r in allg if r['paired']])]:
                summary.append(dict(model=group,scope=kind,goal=goal,**metrics(sub)))
        for skill in sorted({r['skill'] for r in short}):
            summary.append(dict(model=group,scope=skill,goal='short',**metrics([r for r in short if r['skill']==skill])))
        for k in ['L','R','S']:
            summary.append(dict(model=group,scope='true8_'+k,goal='short',**metrics([r for r in short if r['actual']==k])))
        for goal in ['medium','fixed']:
            other={r['file']:r for r in q if r['goal']==goal}
            for r in short:
                if r['file'] not in matched:continue
                b=other[r['file']]
                pairs.append(dict(model=group,file=r['file'],id=r['id'],change=goal,delta_w=b['w']-r['w'],delta_ade=b['ade']-r['ade'],changed=r['sign']!=b['sign'],delta_y5=b['y5']-r['y5']))
    if len(groups)==2:
        for a,b in zip(detail[:1347],detail[1347:]):
            assert (a['file'],a['goal'],a['truth'])==(b['file'],b['goal'],b['truth'])
        assert len(rows)==2694
        with (root/'predictions.jsonl').open('w') as f:
            for rec in detail:f.write(json.dumps(rec)+'\n')
        write('diagnosis.csv',rows);write('metrics.csv',summary);write('paired.csv',pairs)
        (root/'metrics.json').write_text(json.dumps(summary,indent=1))
    for s in summary:
        if s['scope'] in ('paired','straight') or (s['scope']=='all' and s['goal']=='short'):
            print(s['model'],s['scope'],s['goal'],*[round(s[k],4) for k in ['n','episodes','distance','cmdL','cmdR','neg','ade','fde','y5','w','correct5','turn5','left','wantL','direct','directN','x8','tx8','agree']])
if __name__=='__main__':main(('base',) if '--base' in sys.argv else ('base','lora'))
