from short import Camera
from pathlib import Path
import json,os,math,shutil,time
import numpy as np

def plan(L,scene):
 rows=[r for r in json.load(open(scene/'tasks.json'))['tasks'] if r['task_type']=='follow_lane']
 for i in range(32 if L=='A' else 8):
  for k,count in enumerate([40,30,20,20,20,15]):
   if i>=count*(4 if L=='A' else 1)//5: continue
   n=i+(0 if L=='A' else count*4//5)
   row=rows[1+(n+k)%3]
   d=(-1)**(n+k)
   x=row['spawn'][0];h=d*math.pi/2
   skill=['turn','entry','under','over','stop','language'][k]
   for sign in ([0,1,2,3] if k==5 else [1,-1]):
    y=row['spawn' if d>0 else 'goal'][1]+d*[-2.7,-1.85,-2.7,-2.7,2.1+n*.23,2.3+n*.21][k]
    R=1.16+.055*((n*7)%12)+.001*n
    length=6.65+.13*(n%6)
    if k in [0,2,3]:
     theta=0 if k==0 else .48+.08*(n%7)
     bias=[0,0,-1,1][k]*math.radians(12+n%10)
     def arc(u):return [x-d*sign*R*(1-math.sin(u)),y+d*R*(1-math.cos(u))]
     spawn=[*arc(theta),h+sign*(theta-math.pi/2+bias)]
     if k==0:spawn[0]-=d*sign*(.54+.065*(n%7))
     line=([spawn[:2]] if not k else [])+[arc(u) for u in np.linspace(theta,math.pi/2,24)]
     label=6+(sign<0)
    else:
     length=5.25+.02*n if k==1 else 1.15+.25*n+.11*sign
     lat=sign*(.28+.032*(n%9) if k==1 else .08) if k!=5 else .07*(n%3-1)
     spawn=[x-d*lat,y,h+(sign*math.radians(15+n) if k==1 else 0)]
     line=[[x,y]]
     label=sign if k==5 else (5 if k==1 else 4)
    goal=[x,y+d*length,h] if k!=5 else None
    if goal:line.append(goal[:2])
    yield dict(skill=skill,spawn=spawn,goal=goal,line=line,label=label,group=n,radius=R if k in [0,2,3] else None)

def collect(reset,step,capture,meta,scene,dt,dirs,rings,*args):
 L=os.environ['L'];cam=Camera()
 jobs=list(plan(L,scene))
 assert len(jobs)==(256 if L=='A' else 64) and abs(dt-1/60)<1e-7
 Path(L+'.json').write_text(json.dumps(jobs))
 for i,b in enumerate(jobs):
    if i==14 and L=='A':
        while not Path('pilot.ok').exists():time.sleep(2)
    dest=Path('raw')/('%s%03d.npz'%(L,i))
    if dest.exists():continue
    assert shutil.disk_usage('.').free>25*2**30
    g=b['goal'];k=b['label'];sx,sy,sh=b['spawn']
    for trial in range(60):
        reset(sx+.009*((trial+2)%5-2),sy+.01*((trial//5+6)%12-6),sh)
        for j in range(60):s,f,p,r=step(0.,0.)
        if math.dist(s[1:3],(sx,sy))<.06 and abs(math.remainder(s[3]-sh,math.tau))<.06 and abs(s[4])<.05 and abs(s[5])<.08 and f<=.01:break
    else:raise RuntimeError(('reset',dest,s))
    if g:
        line=np.array(b['line']);ds=np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
        length=math.dist(g[:2],(sx,sy))
    else:
        for j in range(30):s,f,p,r=step(.22,0.)
    origin=s;frames=[];states=[];actions=[];track=[];scans=[];stamps=[]
    peak=f;v=w=0.;hold=0;reason='timeout'
    for j in range(1441):
        if j:s,f,p,r=step(v,w)
        peak=max(peak,f)
        yaw=math.remainder(s[3]-origin[3],math.tau)
        dist=math.dist(origin[1:3],s[1:3])
        track.append([*s,dist,yaw,f,v,w])
        if peak>.01:reason='collision';break
        if g:
            u,z=control(dict(task_type='turn' if k>=6 else 'lane',target_speed=.49+.025*(b['group']%4)),s,line,ds)
        elif j%30==0:
            sign=[1,-1,0,0][k]
            err=math.pi/2-sign*yaw
            z=sign*min(.30,err*1.6) if err>.07 else 0.
            u=abs(z) if sign else (.3 if k==2 and dist<1.44 else 0.)
        if j%30==0:
            cam.images={}
            scan,ts=capture(cam,s[0],p,r,j==0)
            stamps.append(ts);scans.append(scan)
            frames.append(np.stack([cam.images[c] for c in ['front','left','right','rear']]))
            states.append([*s[4:],yaw,np.clip(length-dist,-.5,2.) if g else dist])
            actions.append([u,z])
            if np.min(np.asarray(scan)[np.asarray(dirs)[:,0]>.94])<.35:reason='lidar';break
        if g:
            v+=np.clip(u-v,-.015,.015).item();w+=np.clip(z-w,-.04,.04).item()
        else:v,w=u,z
        hold=hold+1 if abs(s[4])<.05 and abs(s[5])<.08 and not u and not z else 0
        if hold>=70:
            good=(math.dist(s[1:3],g[:2])<=.3 and abs(math.remainder(s[3]-g[2],math.tau))<math.pi/12) if g else ((abs(yaw-sign*math.pi/2)<.22 and .6<dist<2.6) if sign else abs(yaw)<.15 and abs(dist-(1.5 if k==2 else 0))<.22)
            reason='success' if good else 'miss'
            break
    np.savez('save.npz',job=json.dumps(b),frames=frames,state=states,cmd=actions,track=track,scan=scans,stamps=stamps,status=reason,peak=peak,origin=origin)
    os.replace('save.npz',dest)
    print('END',dest,b['skill'],reason,len(frames),round(dist,2),round(yaw,2),round(peak,2),time.time(),flush=True)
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

