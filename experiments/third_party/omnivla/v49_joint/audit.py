from pathlib import Path
import numpy as np,json,sys,hashlib
def audit(f):
 a=np.load(f);job=json.loads(str(a['job']));t=a['track'];c=a['cmd'];x=a['frames'];s=a['stamps'];laser=a['scan'];n=len(c)
 row=dict(id=f.stem,skill=job['skill'],label=job['label'],status=str(a['status']),n=n)
 if row['status']!='success':return row
 assert x.shape==(n,4,224,224,3) and x.std((2,3,4)).min()>2
 assert laser.shape==(n,2160) and np.isfinite(laser).any(1).all() and laser.min()>=0
 assert np.max(abs(s-t[::30,:1]))<1e-6 and np.max(abs(np.diff(t[:,0])-1/60))<1e-6
 assert all(np.isfinite(z).all() for z in [c,t,a['state']]) and t[:,8].max()<=.01
 assert abs(t[-60:,4]).max()<.05 and abs(t[-60:,5]).max()<.08
 dx,dy=np.diff(t[:,1:3],axis=0).T
 assert (dx*np.cos(t[:-1,3])+dy*np.sin(t[:-1,3])).sum()>-.02
 w=c[:,1];yaw=t[::30,7]
 if row['label'] in [0,1,6,7]:assert (-1)**row['label']*yaw[-1]>.12
 row.update(left=int(sum(w>.1)),right=int(sum(w<-.1)),brake=int(sum(c[:,0]==0)),sha=hashlib.sha256(x).hexdigest(),rays=laser.shape[1],turn=float(yaw[-1]))
 return row
if __name__=='__main__':
 rows=[audit(f) for f in sorted(Path('raw').glob('*.npz'))]
 ok=[r for r in rows if r['status']=='success']
 assert len({r['sha'] for r in ok})==len(ok)
 print(len(rows),len(ok),[sum(r[k] for r in ok) for k in ['left','right','brake']])
 if 'pilot' in sys.argv:
    assert len(ok)>=14
    Path('pilot.ok').touch()
 else:
    assert len(rows)==320
    Path('manifest.json').write_text(json.dumps(rows,indent=1))
