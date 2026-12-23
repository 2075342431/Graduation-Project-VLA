"""仅离线训练。A 训练，B 固定步数后评估。"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from vla.mapless.model import TemporalPolicy

qa=Path('data/qa')
source=qa/'v49_joint_1222'
base=qa/'v410_1222/opt'
sys.path.insert(0,str(base.resolve()))
from shared import Shared
from policy import instruction
from phrases import train, val

def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def driver():
    c=load(base/'best.pt')
    model=Shared(c['n'])
    model.load_state_dict(c['params'])
    return model

def examples(net, split):
    embedding=load(source/'language.pt')
    agricultural=[instruction(skill,a) for skill,a in
                  [('straight',0),('entry',0),('turn',-90),('turn',90)]]
    rows=[]
    for f in sorted((source/'features').glob(split+'*.pt')):
        with np.load(source/'raw'/(f.stem+'.npz')) as a:
            assert str(a['status'])=='success'
            label=json.loads(str(a['job']))['label']
            v=torch.tensor(a['state'][:,:2],dtype=torch.float32)
            teacher=torch.tensor(a['state'][:,2:],dtype=torch.float32)
            cmd=torch.tensor(a['cmd'],dtype=torch.float32)
        phrase=agricultural[label-4] if label>=4 else (
            train[label][int(f.stem[1:])%len(train[label])] if split=='A' else val[label])
        views,txt=net.encode(load(f)[None].cuda(),embedding[phrase][None].cuda())
        assert len(v)==views.size(1)
        prior=torch.cat([torch.zeros_like(cmd[:1]),cmd[:-1]])
        rows.append((views[0].cpu(),txt[0],v,prior,teacher,cmd,
                     torch.full((len(v),),label),torch.ones(len(v))))
    return tuple((torch.stack(x) if i==1 else pad_sequence(x,batch_first=True)).cuda()
                 for i,x in enumerate(zip(*rows)))

def metrics(out, targets):
    motion,cmd,y,mask=targets
    avg=lambda x:(x*mask).sum()/mask.sum()
    stop=(cmd[:,:,0]<.001).float()
    return dict(yaw=avg(abs(out['motion'][:,:,0]-motion[:,:,0])),
                progress=avg(abs(out['motion'][:,:,1]-motion[:,:,1])),
                speed=avg(abs(out['speed']-cmd[:,:,0])),
                angular=avg(abs(out['angular']-cmd[:,:,1])),
                brake=avg(F.binary_cross_entropy_with_logits(out['stop'],stop,reduction='none')),
                intent=avg(F.cross_entropy(out['intent'].transpose(1,2),y,reduction='none')),
                stop_error=avg(((out['stop']>=0)!=stop.bool()).float()))

if __name__=='__main__':
    root=qa/'mapless_v5_1223'
    root.mkdir(exist_ok=True)
    prep=TemporalPolicy(driver()).cuda()
    a,b=[examples(prep,k) for k in 'AB']
    assert [len(a[0]),len(b[0])]==[256,64]
    print('frames',int(a[-1].sum()),int(b[-1].sum()))
    results={}
    for recurrent in [False,True]:
        torch.manual_seed(502)
        name='gru' if recurrent else 'frame'
        net=TemporalPolicy(driver(),recurrent).cuda().train()
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001)
        for i in range(900):
            ix=torch.randint(len(a[0]),(32,),device='cuda')
            batch=[x[ix] for x in a]
            out,_=net(*batch[:4])
            r=metrics(out,batch[4:])
            loss=r['yaw']+r['progress']+r['speed']+2*r['angular']+.2*r['brake']+.05*r['intent']
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
            if i%300==299:print(name,i+1,float(loss.detach()))
        net.eval()
        with torch.no_grad():
            out,_=net(*b[:4])
            results[name]={k:float(v) for k,v in metrics(out,b[4:]).items()}
            state=None
            for j in range(b[0].size(1)):
                step,state=net(b[0][:,j:j+1],b[1],b[2][:,j:j+1],b[3][:,j:j+1],state)
                for k in step:torch.testing.assert_close(step[k][:,0],out[k][:,j],atol=.0002,rtol=.0002)
            print(name,results[name])
        torch.save(dict(recurrent=recurrent,params=net.state_dict()),root/(name+'.pt'))
    (root/'metrics.json').write_text(json.dumps(results,indent=2))
