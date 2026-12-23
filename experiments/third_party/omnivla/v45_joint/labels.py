import io,json,csv,math,h5py
from pathlib import Path
import numpy as np
from PIL import Image

root=Path('../v4_bulk_xv5h9a9b')
tasks={q['name']:q for c in 'AB' for q in json.load(open(root/(c+'.json')))}
out=Path('labels')
out.mkdir(exist_ok=True)
with open('manifest.jsonl','w') as manifest:
 for row in csv.DictReader(open(root/'result/episodes.csv',encoding='utf-8-sig')):
    uid=row['id']
    if row['group']!='full':continue
    assert row['success']=='True' and row['contact']=='False'
    q=tasks[uid]
    skill=q['task_type']
    lang=q['instruction']
    length=math.dist(q['spawn'][:2],q['goal'][:2])
    with h5py.File(row['path']) as f:
        t=f['t'][:]
        od=f['odom'][:]
        c=f['cmd'][:]
        assert np.allclose(np.diff(t),.5,atol=.001)
        for key in ['camera_valid','camera_left_valid','camera_right_valid','odom_valid','cmd_valid']:assert f[key][:].all()
        frames=np.stack([[np.asarray(Image.open(io.BytesIO(f[k][i].tobytes())).convert('RGB').resize((224,224))) for k in ['rgb_jpeg','camera_left_jpeg','camera_right_jpeg']] for i in range(len(t))])
        ix=np.abs(t[:,None]-od[:,0]).argmin(1)
        assert np.max(abs(od[ix,0]-t))<.01 and np.allclose(od[:,0],c[:,0])
        state=od[ix,1:]
        remaining=length-np.linalg.norm(state[:,:2]-state[0,:2],axis=1)
        future=ix[:,None]+np.arange(1,9)*24
        mask=future<len(od)
        a=od[future.clip(max=len(od)-1),1:]
        x,y,h=(a[:,:,:3]-state[:,None,:3]).transpose(2,0,1)
        co=np.cos(state[:,2:3]);si=np.sin(state[:,2:3])
        target=np.stack([x*co+y*si,y*co-x*si,np.cos(h),np.sin(h),a[:,:,3]],axis=2)
        target[~mask]=0
        cmd=c[ix,1:]
        stop=cmd[:,0]<.001
        stable=stop & (abs(state[:,3])<.05) & (abs(state[:,4])<.08)
        complete=np.array([i>=2 and stable[i-2:i+1].all() for i in range(len(t))])
        assert stop[-1] and complete[-1]
        np.savez(out/(uid+'.npz'),frames=frames,t=t,state=state[:,3:],remaining=remaining,target=target,mask=mask,cmd=cmd,stop=stop,complete=complete,lang=lang,length=length)
        print(json.dumps(dict(id=uid,skill=skill,instruction=lang,meters=length,frames=len(t),stop=int(stop.sum()),complete=int(complete.sum()),source=row['path'],sha256=row['sha256'],reason='goal',split=row['split'])),file=manifest,flush=True)
