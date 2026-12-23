"""V4.5 同起点闭环。真值路线仅用于评分和越界保护。"""
import os, json, math, time, shutil
from pathlib import Path
import numpy as np
import h5py
from collect_episodes import Episode, offset_spawn
from vla.data.episode_contract import validate_episode
from ranger_cameras import mounts

from PIL import Image
from policy import decode,instruction
import io
class Cam:
 def add_scan(self,t,r): self.scan=r
 def add_image(self,m):
  self.rgb=Image.frombytes('RGB',(m.width,m.height),bytes(m.data))
  return True
 def add_camera(self,n,m):
  setattr(self,n,Image.frombytes('RGB',(m.width,m.height),bytes(m.data)))
  return True
def plan(scene):
 rows=[r for r in json.loads((scene/'tasks.json').read_text())['tasks'] if r['task_type']=='follow_lane']
 assert len(rows)>=5
 for block in range(5):
  for k,typ in enumerate(['straight','lat','yaw','combo','entry','turn']):
   row=rows[(block+k)%len(rows) if block<4 else -1]
   x,a,b=row['spawn'][0],row['spawn'][1],row['goal'][1]
   for sign in (1,-1):
    d=(-1)**(block+k) if block<4 else sign
    if typ=='straight' and block<4:d*=sign
    h=d*math.pi/2
    start=3+block*2+(.8 if sign<0 else 0)
    if k>=4:start=-1.8 if k==4 else -2.7
    y=(a if d>0 else b)+d*start
    lat=sign*[0,.27+.03*block,0,.26,-.39,2.16][k]
    ang=sign*[0,0,12+block,(-1)**(block//2)*10,26,-90][k]
    spawn=list(offset_spawn((x,y,h),lat,math.radians(ang)))
    goal=[x,y+d*(5.6 if k<5 else 7),h]
    line=[[x,y],goal[:2]]
    if k==5:line=[spawn[:2]]+[[x-d*sign*1.43*(1-math.sin(u)),y+d*1.43*(1-math.cos(u))] for u in np.linspace(0,math.pi/2,25)]+[goal[:2]]
    if typ=='straight' and block>0:continue
    yield dict(id=os.environ['L']+'%02d'%(12*block+2*k+1+(sign<0)),lane=row['lane_id'],skill=typ,spawn=spawn,goal=goal,line=line,lat=lat,ang=ang)
def collect(reset,step,capture,meta,scene,dt,dirs,rings,*args):
 assert abs(dt-1/60)<1e-6
 L=os.environ['L'];jobs=list(plan(scene));Path(L+'.plan.json').write_text(json.dumps(jobs))
 cam=Cam()
 def init(g):
  for trial in range(25):
   dx=[0,.018,-.018,.034,-.034,.047,-.047,.009][(trial-1)%8] if trial else 0
   dy=[.035,-.035,0][(trial-1)//8] if trial else 0
   reset(g[0]+dx,g[1]+dy,g[2])
   for _ in range(90):s,f,p,r=step(0.,0.)
   if math.dist(s[1:3],g[:2])<.06 and abs(math.remainder(s[3]-g[2],math.tau))<.06 and abs(s[4])<.05 and abs(s[5])<.08 and f<=.01:return s,f,p,r
   print('RESET',g,s,f,flush=True)
  return None
 for job in jobs:
  uid=job['id'];g=job['goal'];goal=uid+'.jpg'
  lang=instruction(job['skill'],job['ang'])
  length_cmd=math.dist(job['spawn'][:2],g[:2])
  line=np.array(job['line']);delta=np.diff(line,axis=0);length=np.linalg.norm(delta,axis=1);ds=np.r_[0,length.cumsum()]
  for i in [3]:
   key=uid+str(i);dest=Path(key+'.json')
   if dest.exists():continue
   assert shutil.disk_usage('.').free>25*2**30
   z=init(job['spawn'])
   if not z:raise RuntimeError(("reset",uid))
   s,f,p,r=z
   origin=s[1:4]
   trace=[];frames=[];reason='';hold=0;v=w=0.;peak=0
   for j in range(60*38+1):
    if j:s,f,p,r=step(v,w)
    t,x,y,h,vb,wz=s
    peak=max(peak,f)
    left=math.hypot(g[0]-x,g[1]-y);yaw=math.degrees(math.remainder(h-g[2],math.tau))
    rel=[x,y]-line[:-1];u=np.clip((rel*delta).sum(1)/length**2,0,1)
    e=np.linalg.norm(rel-u[:,None]*delta,axis=1);q=e.argmin()
    cte=float(e[q])*np.sign(delta[q,0]*rel[q,1]-delta[q,1]*rel[q,0])
    progress=float((ds[q]+length[q]*u[q])/ds[-1])
    trace.append([j/60,x,y,h,vb,wz,cte,left,yaw,progress,f,v,w])
    hold=hold+1 if left<=.30 and abs(yaw)<=15 and abs(vb)<=.05 and abs(wz)<=.08 else 0
    if f>.01:reason='contact'
    elif abs(cte)>1.25:reason='boundary'
    elif hold>=61:reason='success'
    elif j>=2280:reason='timeout'
    if j%30==0 or reason:
     capture(cam,t,p,r,j==0)
     scan=np.array(cam.scan);front=float(scan[np.asarray(dirs)[:len(scan),0]>.94].min())
     if not reason and front<.35:reason='lidar'
     cam.rgb.resize((320,180)).save(key+'_%03d.jpg'%len(frames),quality=82)
     pred=[]
     if not reason:
      def compress(img):
       buf=io.BytesIO()
       img.save(buf,format='JPEG',quality=88)
       return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB').resize((224,224)))
      np.save('obs.npy',np.stack([compress(im) for im in (cam.rgb,cam.left,cam.right)]))
      remain=length_cmd-math.dist(origin[:2],(x,y))
      Path('ask').write_text(json.dumps([uid,lang,[vb,wz,math.remainder(h-origin[2],math.tau),max(-.5,min(2.,remain))],j/60,False]));os.replace('ask','req')
      until=time.time()+480
      while not Path('res').exists():
       assert time.time()<until
       time.sleep(.005)
      pred=json.loads(Path('res').read_text());Path('res').unlink()
      v,w=decode(pred)
     frames.append([j,min(100.,front),pred])
    if reason:break
   obj=dict(**job,instruction=lang,meters=length_cmd,model=i,status=reason,peak=peak,trace=trace,frames=frames)
   Path('result.tmp').write_text(json.dumps(obj,allow_nan=False));os.replace('result.tmp',dest)
   print('END',key,reason,j,round(left,2),round(yaw,1),time.time(),flush=True)
 if len(list(Path('.').glob(L+'??3.json')))==52:Path('done').touch()
