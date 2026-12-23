from phrases import test
from policy import decode
import math,os,json,time
import numpy as np
from pathlib import Path
from PIL import Image
class Camera:
 def add_image(self,m): return self.add_camera('front',m)
 def add_camera(self,k,m):
    self.images[k]=np.asarray(Image.frombytes('RGB',(m.width,m.height),bytes(m.data)).resize((224,224)))
    return True
 def add_scan(self,t,r): self.scan=r
def collect(reset,step,capture,meta,scene,dt,dirs,rings,*args):
 L=os.environ['L']
 rows=[q for q in json.load(open(scene/'tasks.json'))['tasks'] if q['task_type']=='follow_lane']
 cam=Camera()
 for i in range(2):
    d=1 if i%2==0 else -1
    row=rows[[2,1,3,2,1,3,2,2][i]]
    x=row['spawn'][0]+(i%3-1)*.12
    y=(row['goal'][1] if d>0 else row['spawn'][1])+d*(1.05+.12*(i%4))
    for k in range(4):
        uid=f'{L}s{i}{k}'
        if Path(uid+'.npz').exists():continue
        reset(x,y,d*math.pi/2)
        peak=0
        for j in range(90):
            s,f,p,r=step(.22 if j>=60 else 0.,0.)
            peak=max(peak,f)
        assert math.dist(s[1:3],(x,y))<.25 and .10<s[4]<.38 and abs(s[5])<.12, (uid,s)
        origin=s
        frames=[];states=[];actions=[];track=[];scans=[]
        v=w=0.;hold=0;reason='timeout'
        sign=[1,-1,0,0][k]
        for j in range(721):
            if j:s,f,p,r=step(v,w)
            peak=max(peak,f)
            yaw=math.remainder(s[3]-origin[3],math.tau)
            dist=math.dist(origin[1:3],s[1:3])
            track.append([*s,dist,yaw,f,v,w])
            if peak>.01:reason='collision';break
            if dist>3.4:reason='boundary';break
            if j%30==0:
                cam.images={}
                scan,_=capture(cam,s[0],p,r,j==0)
                scans.append(scan)
                if np.min(np.asarray(scan)[np.asarray(dirs)[:,0]>.94])<.35:reason='lidar';break
                frames.append(np.stack([cam.images[c] for c in ['front','left','right','rear']]))
                states.append([*s[4:],yaw,dist])
                if False:
                    if sign:
                        err=math.pi/2-sign*yaw
                        w=sign*min(.30,max(.0,err*1.6)) if err>.07 else 0.
                        v=abs(w)
                    else:v,w=(.3 if k==2 and dist<1.44 else 0.),0.
                else:
                    np.save('obs.npy',frames[-1][:3])
                    Path('temp').write_text(json.dumps([uid,test[i][k],states[-1],j/60,False]))
                    os.replace('temp','req')
                    start=time.time()
                    while not Path('res').exists():
                        assert time.time()-start<90
                        time.sleep(.005)
                    v,w=decode(json.loads(Path('res').read_text()));Path('res').unlink()
                actions.append([v,w])
            hold=hold+1 if abs(s[4])<.05 and abs(s[5])<.08 and not v and not w else 0
            if hold>=65:
                good=(abs(yaw-sign*math.pi/2)<.22 and .6<dist<2.6) if sign else abs(yaw)<.15 and abs(dist-(1.5 if k==2 else 0))<.22
                reason='success' if good else 'miss'
                break
        np.savez('save.npz',frames=frames,state=states,cmd=actions,track=track,scan=scans,status=reason,peak=peak,origin=origin)
        os.replace('save.npz',uid+'.npz')
        print('END',uid,reason,round(dist,2),round(yaw,2),round(peak,2),flush=True)
