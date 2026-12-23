"""在扩采前以真实未来位移验证闭环方向与同步。"""
import json
import cv2,h5py,numpy as np
from vla.data.omnivla_contract import build_omnivla_samples

def gate(out):
    rows=[]
    for i in range(1,13):
        path=out/'episodes'/f'A{i:03d}.h5'
        s=build_omnivla_samples(path)[0]
        with h5py.File(path) as f:
            assert f.attrs['success'] and f['contact_max_N'][:,1].max()<=.01
            assert np.max(abs(f['sensor_t'][:]-f['t'][:][:,None]))<1e-6
            assert np.allclose(f['scan'][:],f['lidar_ranges'][:,:360])
            assert np.all(np.isfinite(f['lidar_ranges'][:]).sum(axis=1)>100)
            for key in ('rgb_jpeg','camera_left_jpeg','camera_right_jpeg','camera_rear_jpeg'):
                frames=[cv2.imdecode(a,0) for a in f[key][:]]
                assert all(a is not None and a.std()>3 for a in frames)
                assert np.abs(frames[0].astype(float)-frames[5]).mean()>1
            w=float(f['cmd'][0,2])
            cte=float(f['cte'][0])
            yaw=float(f['heading_err'][0])
            expect=-np.sign(np.arctan2(cte,1.02)+yaw)
            x,y=s.actions[-1,:2]*.1
            assert x>.8 and w*expect>.02 and y*expect>.015
            assert abs(f['cte'][-1])<.12 and abs(f['heading_err'][-1])<.12
            rows.append(dict(id=path.stem,cte=cte,yaw=yaw,w=w,x=float(x),y=float(y),cte_end=float(f['cte'][-1])))
    assert sum(r['y']>0 for r in rows)==6
    (out/'pilot.ok').write_text(json.dumps(rows,indent=2))
    print('PILOT passed',flush=True)
