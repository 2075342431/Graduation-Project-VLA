from short import Camera
from policy import decode,instruction
from pathlib import Path
from PIL import Image
import math,json,os,time,numpy as np
def collect(reset,step,capture,meta,scene,dt,dirs,rings,*args):
 L=os.environ['L'];cam=Camera()
 rows=json.load(open(scene/'tasks.json'))['tasks']
 for case in range(8):
    uid=L+'swap'+str(case);dest=Path(uid+'.json')
    if dest.exists():continue
    d=1 if case%4<2 else -1
    sign=1 if case%2==0 else -1
    i=2 if case<4 else (1 if -d*sign>0 else len(rows)-2)
    j=i-d*sign
    x=rows[i]['spawn'][0];xx=rows[j]['spawn'][0]
    y=rows[i]['goal' if d>0 else 'spawn'][1]
    h=d*math.pi/2
    spawn=[x,y-d*(.65 if case<4 else .85),h]
    reset(*spawn)
    for _ in range(90):s,f,p,r=step(0.,0.)
    assert math.dist(s[1:3],spawn[:2])<.06 and abs(math.remainder(s[3]-h,math.tau))<.06 and abs(s[4])<.05 and f<=.01
    lang='Turn '+('left' if sign==1 else 'right')+' and stop.'
    plan=[('exit','Drive forward 1.5 meters then stop.',1.5),('turn1',lang,1.4),('cross','Drive forward 1.5 meters then stop.',1.5),('turn2',lang,1.4),('follow',instruction('straight',0),4.5)]
    reason='success';v=w=0.;peak=0;states=[];commands=[];phases=[];start=s[0]
    for k,(name,txt,length) in enumerate(plan):
        origin=s;hold=0
        for tick in range(1441):
            if tick:s,f,p,r=step(v,w)
            peak=max(peak,f)
            yaw=math.remainder(s[3]-origin[3],math.tau);dist=math.dist(s[1:3],origin[1:3])
            states.append([s[0]-start,*s[1:],k,v,w,f])
            if f>.01:reason='contact';break
            if tick%30==0:
                cam.images={};scan,_=capture(cam,s[0],p,r,k==tick==0)
                if min(np.asarray(scan)[np.asarray(dirs)[:,0]>.94])<.35:reason='lidar';break
                frames=np.stack([cam.images[c] for c in ['front','left','right']])
                Image.fromarray(frames[0]).save(uid+'_%03d.jpg'%len(commands))
                np.save('obs.npy',frames)
                Path('temp').write_text(json.dumps([uid+name,txt,[s[4],s[5],yaw,dist if k<4 else max(-.5,min(2.,length-dist))],tick/60,False]))
                os.replace('temp','req');ts=time.time()
                while not Path('res').exists():
                    assert time.time()-ts<90
                    time.sleep(.005)
                pred=json.loads(Path('res').read_text());Path('res').unlink();v,w=decode(pred)
                commands.append([s[0]-start,k,v,w,pred['intent']])
            hold=hold+1 if abs(s[4])<.05 and abs(s[5])<.08 and not v and not w else 0
            if hold>=65:
                if k in (0,2) and (abs(dist-1.5)>.22 or abs(yaw)>.15):reason='straight_miss'
                if k in (1,3) and (abs(yaw-sign*math.pi/2)>.22 or not .6<dist<2.6):reason='turn_miss'
                if k==3 and (abs(s[1]-xx)>.95 or abs(math.remainder(s[3]+h,math.tau))>.35):reason='alignment'
                if k==4 and (abs(s[1]-xx)>.30 or (y-s[2])*d<2.5 or abs(math.remainder(s[3]+h,math.tau))>math.pi/12 or abs(dist-length)>.30):reason='finish_miss'
                break
        else:reason='timeout'
        phases.append([name,reason,s[1],s[2],s[3],s[0]-start])
        if reason!='success':break
        s,f,p,r=step(0.,0.)
    Path('swap.tmp').write_text(json.dumps(dict(id=uid,spawn=spawn,target_x=xx,edge=y,sign=sign,status=reason,peak=peak,phases=phases,commands=commands,trace=states,plan=plan)))
    os.replace('swap.tmp',dest)
    print('END',uid,reason,name,round(s[1]-xx,3),flush=True)
 Path('done').touch()
