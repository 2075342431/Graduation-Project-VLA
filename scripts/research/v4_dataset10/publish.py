from pathlib import Path
import json,csv,shutil,zipfile,hashlib,collections
import numpy as np
root=Path(__file__).resolve().parent
v=root/'v1.0'
out=root/'report'
out.mkdir(exist_ok=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
for k in ('diagnosis.csv','metrics.csv','paired.csv','predictions.jsonl','metrics.json','model.sha256','README.md'):
    shutil.copyfile(root/k,out/k)
for k in ['version.json','train.csv','val.csv','balanced.csv','stratified_order.csv','variants.csv','failures.csv','episodes.csv']:
    shutil.copyfile(v/k,out/k)
with zipfile.ZipFile(out/'scripts.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in [*root.glob('*.py'),root/'run.sh',root/'template.html',root/'README.md']:z.write(p,p.name)
records=[json.loads(t) for t in (root/'predictions.jsonl').read_text().splitlines()]
data={}
for r in records:
    if r['file'] not in data:data[r['file']]={}
    data[r['file']][r['model']+'_'+r['goal']]=r
jobs=read(root/'diagnosis.csv')
examples={}
for skill in ['lat','yaw','combo','entry','turn','straight']:
    for k in ['L','R','S']:
        a=[j for j in jobs if j['group']=='base' and j['goal']=='short' and j['skill']==skill and j['ref5']==k]
        if not a:continue
        r=max(a,key=lambda x:(x['paired']=='True',abs(float(x['ty5']))))
        name=r['file']
        d=data[name]
        with np.load(v/'samples'/'val'/name,allow_pickle=False) as f:
            (out/(name+'.jpg')).write_bytes(f['current_front_jpeg'].tobytes())
        for x in d.values():shutil.copyfile(root/'targets'/x['jpg'],out/x['jpg'])
        examples[name]=dict(label=k,paired=r['paired'],skill=skill,d=d)
checks=read(v/'variants.csv')
for r in checks:assert digest(v/r['relative_path'])==r['sha256']
assert len(checks)==10589
m=json.loads((root/'metrics.json').read_text())
page=(root/'template.html').read_text().replace('METRICS_JSON',json.dumps(m)).replace('CASES_JSON',json.dumps(examples)).replace('REMOTE_PATH',str(v))
(out/'index.html').write_text(page)
(out/'checksums.txt').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(out.iterdir()) if p.name!='checksums.txt'))
print('verified',len(checks),'cases',len(examples))
