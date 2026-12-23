"""V5.2–5.4 合成序列接口实验。观测为抽象事件，不能衡量视觉或真实导航。"""
import json
import random
import torch
from torch.nn import functional as F
from vla.mapless.mission import MissionPolicy


def batch(seed, count, gap):
    rng = random.Random(seed)
    phrases, seqs, queries = [], [], []
    for i in range(count):
        n = 1+i%3
        phrases.append(f'进入第{n}个入口，寻找水箱，找到后停车')
        row = []
        def add(obs, event, plan, stage):
            row.append([obs,event,plan,stage])
        for j in range(n):
            for _ in range(rng.randint(1,gap)):
                add(0,0,0,0)
            if rng.random()<.35:
                add(2,2,4,0)
            queries.append((i,len(row)))
            add(1,1,int(j+1==n),int(j+1==n))
        for _ in range(rng.randint(1,gap)):
            add(3,0,2,1)
        if rng.random()<.5:
            add(4,3,2,1)
        if rng.random()<.7:
            add(5,1,3,2)
        else:
            add(6,1,5,3)
        seqs.append(torch.tensor(row))
    padded=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True,padding_value=-100)
    obs=F.one_hot(padded[:,:,0].clamp_min(0),7).float()
    return phrases,obs,dict(zip(('event','plan','progress'),padded[:,:,1:].unbind(-1))),torch.tensor(queries).T


def evaluate(model):
    phrases,x,y,(b,t)=batch(5400,300,9)
    text=model.encode(phrases)
    out,_=model(x,text)
    state=None
    for j in range(x.size(1)):
        step,state=model(x[:,j:j+1],text,state)
        for k in out:
            torch.testing.assert_close(step[k][:,0],out[k][:,j],atol=1e-5,rtol=1e-4)
    reset,_=model(x[b,t,None],text[b])
    correct=out['plan'].argmax(-1)==y['plan']
    def rate(v):
        return [int(v.sum()),v.numel()]
    return dict(entrance=rate(correct[b,t]),
                reset=rate(reset['plan'][:,0].argmax(-1)==y['plan'][b,t]),
                recover=rate(correct[y['event']==2]),
                wrong_stop=rate(correct[y['event']==3]),
                terminal=rate(correct[y['progress']>=2]),
                whole=rate((correct | (y['plan']==-100)).all(1)))


if __name__=='__main__':
    torch.manual_seed(52)
    net=MissionPolicy(7)
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for i in range(500):
        phrases,x,y,_=batch(i,36,4)
        out,_=net(x,net.encode(phrases))
        loss=sum(F.cross_entropy(out[k].transpose(1,2),v) for k,v in y.items())
        loss=loss+F.cross_entropy(out["plan"][x[:,:,1].bool()],y["plan"][x[:,:,1].bool()])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        print(json.dumps(evaluate(net.eval())))
    torch.save(net.state_dict(),'mission_probe.pt')
