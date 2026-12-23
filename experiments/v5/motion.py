from train import *
from vla.mapless.model import MotionMemory

def data(split):
    rows=[]
    for f in sorted((source/'raw').glob(split+'*.npz')):
        a=np.load(f)
        t=a['track']
        n=len(a['cmd'])
        inputs=np.zeros((n,30,2))
        inputs[1:]=t[1:(n-1)*30+1,4:6].reshape(-1,30,2)
        rows.append((torch.Tensor(inputs),torch.Tensor(t[::30,[7,6]]),torch.ones(n)))
    return [pad_sequence(x,batch_first=True).cuda() for x in zip(*rows)]

if __name__=='__main__':
    torch.manual_seed(503)
    net=MotionMemory().cuda()
    x,y,m=data('A')
    opt=torch.optim.AdamW(net.parameters(),lr=.007)
    prior=torch.cat([torch.zeros_like(y[:,:1]),y[:,:-1]],1)
    for i in range(1300):
        p=net(x.flatten(0,1),prior.flatten(0,1)).reshape_as(y)
        loss=(((p-y)**2)*m.unsqueeze(-1)).sum()/m.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        x,y,m=data('B')
        h=torch.zeros_like(y[:,0])
        pred=[]
        for step in x.unbind(1):
            h=net(step,h)
            pred.append(h)
        print('B rollout MAE',((torch.stack(pred,1)-y).abs()*m.unsqueeze(-1)).sum((0,1))/m.sum())
    lengths=torch.zeros(8)
    for k in (4,5,6,7):
        tasks=[q for q in json.load(open(source/'A.json')) if q['label']==k]
        lengths[k]=float(np.median([np.linalg.norm(np.array(q['goal'][:2])-q['spawn'][:2]) for q in tasks]))
    print('A task priors',lengths)
    torch.save(dict(params=net.cpu().state_dict(),lengths=lengths),qa/'mapless_v5_1223/motion.pt')
