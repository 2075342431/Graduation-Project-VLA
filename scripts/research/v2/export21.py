import json,sys,io,base64,collections
from pathlib import Path
from PIL import Image
root=Path(sys.argv[1])
def lines(path):return [json.loads(l) for l in path.open()]
rows=[]
for name in 'AB':
    folder=root/name
    if not (folder/'results.jsonl').exists():continue
    for r in lines(folder/'results.jsonl'):
        p=folder/r['id']
        steps=lines(p/'steps.jsonl')
        frames=lines(p/'frames.jsonl')
        samples=lines(p/'decisions.jsonl') if r['samples'] else []
        assert len(samples)==r['samples'] and len(frames)==r['frames']
        for d in samples:
            assert len(d['input']['history'])<=9 and d['label_start']>d['observation_step']
        r['distance']=sum(__import__('math').dist(a['audit_pose'][:2],b['audit_pose'][:2]) for a,b in zip(steps,steps[1:]))
        r['clouds']=len(list(p.glob('lidar_*.npy')))
        r['path']=[]
        for f in frames:
            k=f['step']
            s=steps[k-1];assert s['step']==k
            assert (p/f'{k}_depth.npy').exists()
            r['path'].append([round(s['time'],2),*s['audit_pose'][:2],*s['applied']])
            for view in ('front','left','right','rear'):
                assert (p/f'{k}_{view}.jpg').is_file()
        rows.append(r)
(root/'stats.json').write_text(json.dumps(rows,ensure_ascii=False))
for name in 'AB':
 for mode in ('recover','entry','exit','follow'):
    group=[r for r in rows if r['layout']==name and r['mode']==mode]
    print(name,mode,collections.Counter(r['status'] for r in group),sum(r['samples'] for r in group))
if len(sys.argv)>2:
    for r in rows:
        p=root/r['layout']/r['id']
        out=root/'preview'/r['id']
        out.mkdir(parents=True,exist_ok=True)
        if (out/f"{len(r['path'])-1}.jpg").exists():continue
        for j,f in enumerate(lines(p/'frames.jsonl')):
            im=Image.new('RGB',(640,360))
            for i,view in enumerate(('front','rear','left','right')):
                with Image.open(p/f"{f['step']}_{view}.jpg") as frame:
                    im.paste(frame.resize((320,180)),((i%2)*320,(i//2)*180))
            im.save(out/f'{j}.jpg',quality=73)
