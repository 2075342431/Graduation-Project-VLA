from audit import root,keys,cv2,np,h5py,json,dump
import shutil
out=root/'result'
pub=out/'report'
pub.mkdir(exist_ok=True)
for name in ['summary.json','episodes.csv','samples.csv','frames.csv','balanced.csv','episodes.json']:
    shutil.copyfile(out/name,pub/name)
for name in ['A.json','B.json','pilot.ok','A.inputs','B.inputs']:
    shutil.copyfile(root/name,pub/name)
episodes=json.loads((out/'episodes.json').read_text())
cases={}
ids=['A023','A024','A001','A002','A009','A013','A026','A138','A029','B026']
for skill in ['turn','entry','combo']:
    ids+= [next((e['id'] for e in episodes if e['id'][0]=='B' and e['skill']==skill and e['full']),None)]
ids+= [next((e['id'] for e in episodes if e['id'][0]=='B' and not e['success']),None)]
for u in dict.fromkeys(ids):
    if not u:continue
    with h5py.File(root/'episodes'/(u+'.h5')) as f:
        folder=pub/u
        folder.mkdir(exist_ok=True)
        states=[]
        for i,t in enumerate(f['t'][:]):
            imgs=[cv2.resize(cv2.imdecode(f[k][i],1),(416,234),interpolation=cv2.INTER_AREA) for k in keys]
            tile=np.vstack([np.hstack(imgs[:2]),np.hstack(imgs[2:])])
            assert cv2.imwrite(str(folder/f'{i}.jpg'),tile,[cv2.IMWRITE_JPEG_QUALITY,86])
            states.append([float(x) for x in [*f['odom_at_img'][i],*f['cmd_at_img'][i],f['scan'][i].min(),f['cte'][i]]])
        cases[u]=dict(states=states,line=json.loads(f.attrs['centerline']))
dump(pub/'cases.json',cases)
