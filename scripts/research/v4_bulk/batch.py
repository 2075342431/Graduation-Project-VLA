"""真值路径跟踪专家。只通过远端桥接的四轮转向和轮速接口驱动。"""
import os, json, math, time, shutil
from pathlib import Path
import numpy as np
import h5py
from collect_episodes import Episode, offset_spawn
from vla.data.episode_contract import validate_episode
from ranger_cameras import mounts

def plan(L,scene,meta):
    rows=[r for r in json.loads((scene/'tasks.json').read_text())['tasks'] if r['task_type']=='follow_lane']
    assert len(rows)==5
    jobs=[]
    for pair in range(80 if L=='A' else 20):
        lane=pair%4
        d=1 if (pair+pair//4)%2==0 else -1
        typ=(['lat','lat','yaw','yaw','combo','combo'][pair] if pair<6 else
             ['straight','entry','turn','lat','combo','yaw','entry','turn','combo','lat','yaw','turn','entry','straight'][((pair-6)*5)%14])
        if pair<6: d=1 if pair%2==0 else -1
        row=rows[lane]
        x,a,b=row['spawn'][0],row['spawn'][1],row['goal'][1]
        y=a if d==1 else b
        h=d*math.pi/2
        for sign in (1,-1):
            n=len(jobs)+1
            uid=f'{L}{n:03d}'
            k=(pair*7+(L=='B')*3)%11
            lat,ang=0.,0.
            length=5.5+.21*k
            start=.8+(pair*3.77+(L=='B')*1.39)%12
            if typ=='lat': lat=sign*(.23+.022*k)
            if typ=='yaw': ang=sign*(10+k)
            if typ=='combo':
                lat=sign*(.21+.017*k)
                ang=sign*(1 if pair%3 else -1)*(8+k)
            if typ=='straight':
                start=0 if sign==1 else start
                if sign==1: length=b-a
            if typ=='entry':
                start=-1.7-.054*k
                ang=sign*(20+2.2*k)
                lat=-sign*(.32+.03*k)
            if typ=='turn':
                start=-2.5-.04*k
                lat=sign*(2.05+.06*k)
                ang=-sign*90.
                length=6.8+.14*k
            y0=y+d*start
            spawn=list(offset_spawn((x,y0,h),lat,math.radians(ang)))
            goal=[x,y0+d*length,h]
            line=[[x,y0],goal[:2]]
            if typ=='turn':
                rad=1.43
                line=[spawn[:2]]+[[x-d*sign*rad*(1-math.sin(u)),y0+d*rad*(1-math.cos(u))]
                                  for u in np.linspace(0,math.pi/2,25)]+[goal[:2]]
            ins='Follow the orchard lane and stop at the indicated point.'
            if typ=='turn': ins='Turn '+('left' if sign>0 else 'right')+' into the orchard lane and stop at the indicated point.'
            if typ=='entry': ins='Enter the orchard lane, recenter and stop at the indicated point.'
            jobs.append(dict(name=uid,trajectory_id='bulk_'+uid,layout_id=meta['base_layout_id'],
                scene_id=meta['scene_id'],base_layout_id=meta['base_layout_id'],lighting_id=meta['lighting_id'],
                split='train' if L=='A' else 'val',lane_id=row['lane_id'],task_type=typ,spawn=spawn,goal=goal,
                lateral_offset=lat,yaw_offset=math.radians(ang),centerline=line,instruction=ins,
                target_speed=.54+.005*k,task_protocol='v4_local_stop_20261221',source=row['name']))
    return jobs

def control(task,state,line,dist):
    t,x,y,h,_,_=state
    dx,dy=np.diff(line,axis=0).T
    proj=np.clip(((x-line[:-1,0])*dx+(y-line[:-1,1])*dy)/(dx**2+dy**2),0,1)
    i=np.argmin((x-line[:-1,0]-proj*dx)**2+(y-line[:-1,1]-proj*dy)**2)
    s=dist[i]+proj[i]*(dist[i+1]-dist[i])
    left=dist[-1]-s
    if left<.15: return 0.,0.
    look=1.02 if task['task_type']!='turn' else .86
    tx,ty=[np.interp(s+look,dist,p) for p in line.T]
    err=math.remainder(math.atan2(ty-y,tx-x)-h,math.tau)
    v=min(task['target_speed']/(1+.45*abs(err)),max(.16,1.1*left))
    w=max(-.52,min(.52,2*v*math.sin(err)/look))
    return float(v),float(w)

def collect(reset,step,capture,meta,scene,dt,dirs,rings,intr,offset,pos,rot):
    out=Path(os.environ['OUT'])
    L=os.environ['L']
    jobs=plan(L,scene,meta)
    planfile=out/(L+'.json')
    encoded=json.dumps(jobs,indent=1)
    if planfile.exists(): assert planfile.read_text()==encoded
    else: planfile.write_text(encoded)
    assert abs(dt-1/60)<1e-7
    for idx,task in enumerate(jobs):
        if L=='A' and idx==12 and not (out/'pilot.ok').exists():
            from pilot import gate
            gate(out)
        dest=out/'episodes'/(task['name']+'.h5')
        if dest.exists():
            validate_episode(dest)
            continue
        assert shutil.disk_usage(out).free>25*2**30 and not (out/'PAUSE').exists()
        begin=time.time()
        print('BEGIN',task['name'],task['task_type'],task['spawn'],flush=True)
        ep=Episode(task,out/'pending',2,four_cameras=True,side_camera_max_dt=.00001)
        ep.goal=task['goal'][:2]
        ep.cam_info=intr
        line=np.array(task['centerline'])
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        reset(*task['spawn'])
        forces,cloud,stamps,applied=[],[],[],[]
        v=w=0.
        stop=None
        failure=''
        for j in range(-59,int((dist[-1]/.42+9)*60)+1):
            state,force,p,r=step(v,w)
            t,x,y,h,vb,wz=state
            forces.append((t,force))
            if force>.01: failure='contact'
            if j<0: continue
            if j==0:
                sx,sy,sh=task['spawn']
                if math.hypot(x-sx,y-sy)>.06 or abs(math.remainder(h-sh,math.tau))>.06 or abs(vb)>.05 or abs(wz)>.08:
                    failure=failure or 'reset'
            ep.add_odom(*state)
            applied.append((t,v,w))
            u,z=control(task,state,line,dist)
            if failure or stop is not None or u==0:
                stop=stop if stop is not None else j
                u=z=0.
            ep.add_cmd(t,u,z)
            if j%30==0:
                ranges,ts=capture(ep,t,p,r,j==0)
                cloud.append(ranges)
                stamps.append(ts)
                if stop is not None and j>=max(120,stop+108): break
            v+=max(-.015,min(.015,u-v))
            w+=max(-.04,min(.04,z-w))
        gx,gy,gh=task['goal']
        recent=np.array(ep.odom[-62:])
        speed=np.linalg.norm(np.diff(recent[:,1:3],axis=0),axis=1)/dt
        if stop is None: failure=failure or 'timeout'
        if np.max(np.hypot(recent[:,1]-gx,recent[:,2]-gy))>.30: failure=failure or 'distance'
        if np.max(np.abs(np.angle(np.exp(1j*(recent[:,3]-gh)))))>math.radians(15): failure=failure or 'heading'
        if max(speed)>.05 or max(abs(recent[:,4]))>.05 or max(abs(recent[:,5]))>.08: failure=failure or 'moving'
        path=Path(ep.save(not failure,failure or 'succeeded'))
        with h5py.File(path,'a') as f:
            f.attrs['goal_yaw']=gh
            f.attrs['source_lane_task']=task['source']
            f.attrs['expert']='truth_pure_pursuit_4ws'
            f.attrs['ros_domain']=int(os.environ['ROS_DOMAIN_ID'])
            f.attrs['contact_scope']='metadata+non_ground_colliders'
            f.attrs['laser_offset']=offset
            f.attrs['camera_mounts_xyzw']=json.dumps([('front',pos,rot),*mounts(pos,rot)])
            f.attrs['sensor_order']='front,left,right,rear,laser,odom,cmd'
            for key,value in [('lidar_ranges',cloud),('lidar_dirs',dirs),('lidar_ring',rings),('sensor_t',stamps),
                              ('contact_max_N',forces),('ramped_cmd',applied)]:
                f.create_dataset(key,data=np.array(value),compression='lzf')
        validate_episode(path)
        path.rename(dest)
        print('END',task['name'],failure or 'ok',len(ep.t),'wall',round(time.time()-begin,2),'err',round(math.hypot(x-gx,y-gy),3),flush=True)
