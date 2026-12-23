"""所有回合按 60 Hz 实测中心位置复查非地面包围盒。"""
import json,h5py,numpy as np
def screen(root,e,frames,samples):
    layout=e['id'][0]
    src=root.parent/'v8_multilayout_bc_vs_correction_nt4d5xu5'/layout/'scene_input'/'colliders.json'
    boxes=json.loads(src.read_text())
    with h5py.File(e['path']) as f:
        e['scope']=f.attrs.get('contact_scope','metadata')
        t,x,y=f['odom'][:,:3].T
        path=np.c_[x,y]
        obs=[(k,b) for k,b in boxes.items() if '/Ground/' not in k and b[2]<.76 and b[5]>.02]
        near=np.full(len(t),np.inf)
        name=''
        for k,b in obs:
            d=np.linalg.norm(np.maximum(np.maximum(b[:2]-path,path-b[3:5]),0),axis=1)
            if d.min()<near.min():name=k
            near=np.minimum(near,d)
        e['box_min']=near.min()
        e['nearest']=name
        e['risk']=bool(near.min()<.45)
        for frame in frames:
            frame['box_m']=near[int(round((frame['t']-t[0])*60))]
        for s in samples:
            s['box_m']=near[30*s['frame']:30*s['target']+1].min()
            if s['box_m']<.45 or (e['risk'] and s['initial']=='full'):
                s['reason']=(s['reason']+'|box_margin').strip('|')
                s['initial']='reject'
