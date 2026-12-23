exec(open('adapted.py').read().split('def infer(')[0])
d=root.joinpath('adapted_run').read_text().strip()
from pathlib import Path
d=Path(d)
rows=list(map(json.loads,open(d/'trace.jsonl')))
for variant in ['lora','base']:
 if variant=='base':
    for mod in mods.values():mod[1].weight.data.zero_()
 for row in rows:
    if row['t'] not in [1.5,14.5,20.5,26.5,32.5,38.5,44.5,50.5,62.5,68.5,80.5]:continue
    im=Image.open(d/row['frame']).convert('RGB')
    vals=[]
    for cmd in [row['instruction'],'Turn left','Turn right','Steer left to go around the tractor and approach the first row','Steer right to go around the tractor and approach the first row','Drive forward','xxxx']:
        lang=cmd!='xxxx'
        r.torch.manual_seed(23);np.random.seed(23)
        a=branch(im,cmd,blank if lang else Image.open(d/row['target']).convert('RGB'),lang)
        vals.append(round(math.degrees(math.atan2(*a[4,:2][::-1])),3))
    print(variant,row['t'],*vals,flush=True)
