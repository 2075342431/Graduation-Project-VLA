"""增量逐帧与逐窗口核验，文件原子落盘。仅调用离线样本读取函数。"""
import ast, hashlib, io, json, os, sys, time
from pathlib import Path
import cv2,h5py,numpy as np
from PIL import Image
from vla.data.episode_contract import validate_episode
from vla.data.omnivla_contract import build_omnivla_samples, export_omnivla_sample_npz, load_omnivla_sample_npz
root=Path(__file__).resolve().parent
qa=root/'checks'
keys=['rgb_jpeg','camera_left_jpeg','camera_right_jpeg','camera_rear_jpeg']
cv2.setNumThreads(1)

def reader():
    path=Path('/workspace/nav-platform/data/omnivla/v4_train.py')
    tree=ast.parse(path.read_text())
    fn=next(f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='_sample_dict')
    ns=dict(np=np,Image=Image,Path=Path,io=io,json=json)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    return ns['_sample_dict']

def sha(data): return hashlib.sha256(data).hexdigest()
def direction(y): return 'L' if y>.05 else 'R' if y<-.05 else 'S'
def angle(a): return np.arctan2(np.sin(a),np.cos(a))
def dump(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,default=lambda n:n.item(),allow_nan=False))
    tmp.replace(path)

def inspect(path,read):
    uid=path.stem
    v=validate_episode(path)
    assert not v.legacy and v.schema_version=='v4.episode.v1'
    with h5py.File(path) as f:
        a=dict(f.attrs)
        t=f['t'][:]
        n=len(t)
        od=f['odom'][:]
        cmd=f['cmd'][:]
        im=f['odom_at_img'][:]
        force=f['contact_max_N'][:]
        contact=force[force[:,1]>.01,0]
        cut=contact[0] if len(contact) else np.inf
        dist=np.linalg.norm(od[:,1:3]-a['goal_global'],axis=1)
        yaw=angle(od[:,3]-a['goal_yaw'])
        vel=np.linalg.norm(np.diff(od[:,1:3],axis=0),axis=1)/np.diff(od[:,0])
        stopped=(dist[-61:].max()<=.30 and abs(yaw[-61:]).max()<=np.pi/12 and
                 abs(od[-61:,4]).max()<=.05 and abs(od[-61:,5]).max()<=.08 and vel[-60:].max()<=.05)
        off=np.linalg.norm(od[0,1:3]-a['spawn'][:2])
        reset=off<=.06 and abs(angle(od[0,3]-a['spawn'][2]))<=.06 and abs(od[0,4])<=.05 and abs(od[0,5])<=.08
        assert a['lane_id']!='lane_05' and a['split']==('train' if uid[0]=='A' else 'val')
        assert np.isfinite(od).all() and np.isfinite(cmd).all()
        assert np.allclose(np.diff(od[:,0]),1/60) and np.allclose(od[:,0],cmd[:,0],atol=1e-7,rtol=0)
        assert np.allclose(np.diff(t),.5) and len(t)==len(im)
        j=np.rint((t-od[0,0])*60).astype(int)
        skew=np.maximum(np.abs(f['sensor_t'][:]-t[:,None]).max(1),abs(od[j,0]-t))
        align=(abs(od[j,1:5]-im).max(1)<1e-5)&(abs(cmd[j,1:]-f['cmd_at_img'][:]).max(1)<1e-5)
        align &= (f['odom_valid'][:]==1)&(f['cmd_valid'][:]==1)
        dx,dy=(a['goal_global']-od[j,1:3]).T
        c,s=np.cos(od[j,3]),np.sin(od[j,3])
        align &= abs(f['goal_ego'][:]-np.c_[dx*c+dy*s,dy*c-dx*s,np.hypot(dx,dy)]).max(1)<1e-5
        cloud=f['lidar_ranges'][:]
        scan=f['scan'][:]
        assert cloud.shape==(n,2160) and np.allclose(scan,cloud[:,:360])
        rings=f['lidar_ring'][:]
        assert len(np.unique(rings))==16 and np.allclose(np.linalg.norm(f['lidar_dirs'][:],axis=1),1)
        hits=np.isfinite(cloud)
        laser=(hits.sum(1)>100)&(np.isfinite(scan).sum(1)>0)&np.all((cloud>=.149)&((cloud<=25)|np.isposinf(cloud)),axis=1)
        counts=[]
        hashes=[]
        small=[]
        for key in keys:
            mask='camera_valid' if key=='rgb_jpeg' else key.replace('jpeg','valid')
            valid=f[mask][:].astype(bool)
            values=f[key][:]
            hashes.append([sha(data) for data in values])
            thumbs=[]
            for i,data in enumerate(values):
                img=cv2.imdecode(data,cv2.IMREAD_COLOR)
                valid[i] &= img is not None and img.shape==(a['camera_height'],a['camera_width'],3) and img.std()>3
                thumbs.append(cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(32,18),interpolation=cv2.INTER_AREA) if valid[i] else np.zeros((18,32),np.uint8))
            counts.append(valid)
            small.append(thumbs)
        np.save(qa/(uid+'.npy'),np.array(small).transpose(1,0,2,3))
        masks=np.array(counts).T
        good=(skew<1e-6)&align&laser&masks.all(1)&np.array([len(set(h))==4 for h in zip(*hashes)])
        frames=[dict(id=uid,frame=i,t=t[i],ok=good[i],camera=''.join(map(str,masks[i].astype(int))),dt_s=skew[i],
                     aligned=align[i],laser=laser[i],hits=hits[i].sum(),scan_min=scan[i].min(),front_sha=hashes[0][i],
                     four_sha=sha(''.join(h[i] for h in hashes).encode()),contact=t[i]>=cut) for i in range(n)]
        initial_cte=f['cte'][0]
        final_cte=f['cte'][-1]
        head=f['heading_err'][:]
        success=bool(a['success'] and reset and not len(contact) and stopped)
        record=dict(id=uid,path=str(path),sha256=sha(path.read_bytes()),schema=v.schema_version,split=a['split'],
           layout=a['layout_id'],scene=a['scene_id'],trajectory=a['trajectory_id'],lane=a['lane_id'],skill=a['task_type'],
           heading='N' if a['goal_yaw']>0 else 'S',spawn_x=a['spawn'][0],spawn_y=a['spawn'][1],spawn_deg=np.degrees(a['spawn'][2]),
           frames=n,seconds=t[-1]-t[0],meters=np.linalg.norm(np.diff(od[:,1:3],axis=0),axis=1).sum(),success=success,
           status=a['status'],reset=reset,start_err=off,stop=stopped,err=dist[-1],yaw_deg=np.degrees(yaw[-1]),
           hold_vmax=vel[-60:].max(),peak_N=force[:,1].max(),contact=len(contact)>0,contact_s=float(cut-t[0]) if len(contact) else '',
           cte_start=initial_cte,cte_end=final_cte,heading_start=np.degrees(head[0]),rotation_deg=np.degrees(np.unwrap(od[:,3])[-1]-od[0,3]),
           max_skew=skew.max(),bad_frames=sum(~good),min_hits=hits.sum(1).min(),scan_min=scan.min(),max_speed=vel.max())
    samples=[]
    for b in build_omnivla_samples(path,allow_empty=True):
        i,k=b.frame_index,b.target_frame_index
        a0=j[i]
        idx=a0+np.arange(1,9)*24
        h=od[a0,3]
        R=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
        xy=(od[idx,1:3]-od[a0,1:3])@R
        dh=od[idx,3]-h
        scale_err=np.max(abs(xy-b.actions[:,:2]*.1))
        rot_err=np.max(abs(np.c_[np.cos(dh),np.sin(dh)]-b.actions[:,2:]))
        goal_err=np.max(abs((od[j[k],1:3]-od[a0,1:3])@R-b.goal_pose[:2]*.1))
        reasons=[]
        if not (good[i:k+1].all() and reset): reasons.append('sensor_or_reset')
        if t[k]>=cut-.5: reasons.append('contact_margin')
        if max(scale_err,rot_err,goal_err)>1e-5: reasons.append('scale')
        u=cmd[a0:idx[-1],1:]
        pred=np.sum(u[:,0]*np.sin(np.cumsum(u[:,1])/60))/60
        x,y=xy[-1]
        if x<.1 or (np.diff(xy[:,0])<-.03).any(): reasons.append('motion')
        if abs(pred)>.05 and abs(y)>.05 and pred*y<0: reasons.append('opposite')
        if not success and (abs(y)<=.05 or abs(y)*np.sign(y*pred)<=0 or not (abs(final_cte)<abs(initial_cte) or abs(head[-1])<abs(head[0]))):
            reasons.append('failed_no_recovery')
        name=f'{uid}_{i:03d}.npz'
        file=root/'raw_npz'/name
        loaded=False
        try:
            if not file.exists(): export_omnivla_sample_npz(b,file)
            copy,images=load_omnivla_sample_npz(file)
            item=read(file)
            assert len(images)==8 and np.array_equal(item['actions'],b.actions) and np.array_equal(copy.goal_pose,b.goal_pose)
            assert copy.episode_path==str(path) and copy.frame_index==i and copy.target_frame_index==k
            assert all(sha(images[side+'_'+key])==hashes[c][ix] for side,ix in [('current',i),('target',k)] for c,key in enumerate(('front','left','right','rear')))
            loaded=True
        except Exception as e:
            reasons.append('load_'+type(e).__name__)
        samples.append(dict(id=uid,frame=i,target=k,split=record['split'],file=name,loaded=loaded,
             x=x,y=y,goal_m=np.linalg.norm(b.goal_pose[:2])*.1,peak_grid=abs(b.actions[:,:2]).max(),err_m=max(scale_err,goal_err),rot_err=rot_err,
             cmd_y=pred,actual=direction(y),command=direction(pred),near_stop=abs(od[idx[-1],4])<.05,
             reason='|'.join(reasons),initial='reject' if reasons else 'full' if success else 'recovery'))
    return dict(episode=record,frames=frames,samples=samples)

if __name__=='__main__':
    qa.mkdir(exist_ok=True)
    (root/'raw_npz').mkdir(exist_ok=True)
    read=reader()
    while True:
        paths=sorted((root/'episodes').glob('*.h5'))
        for path in paths:
            out=qa/(path.stem+'.json')
            if out.exists() and out.stat().st_mtime>max(path.stat().st_mtime,Path(__file__).stat().st_mtime): continue
            result=inspect(path,read)
            dump(out,result)
            print(path.stem,result['episode']['status'],len(result['samples']),sum(s['loaded'] for s in result['samples']),flush=True)
        if len(paths)==200 or '--watch' not in sys.argv: break
        time.sleep(10)
