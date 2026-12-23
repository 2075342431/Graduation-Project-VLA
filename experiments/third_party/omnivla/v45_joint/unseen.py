"""只测未见句式，禁止用于选模。"""
from joint import *
from encode import Encoder
pairs=[
('Take a left into the orchard row and stop at the marked position.','Take a right into the orchard row and stop at the marked position.'),
('Drive into the lane on your left and halt at the indicated point.','Drive into the lane on your right and halt at the indicated point.'),
('向左转入果树行，在指定位置停稳。','向右转入果树行，在指定位置停稳。'),
('进入左边的果树通道，到指定点停车。','进入右边的果树通道，到指定点停车。')]
enc=Encoder()
emb={s:enc.language(s) for pair in pairs for s in pair}
del enc
torch.cuda.empty_cache()
c=torch.load('best.pt',weights_only=True,map_location='cpu')
net=Joint(c['dim'])
net.load_state_dict(c['model'])
net.eval()
rows=[]
with torch.inference_mode():
 for r in map(json.loads,open('manifest.jsonl')):
    if r['split']!='val':continue
    name=r['id']
    a=np.load('labels/'+name+'.npz')
    z=torch.load('features/'+name+'.pt',weights_only=True)[:1]
    state=torch.tensor(np.c_[a['state'],np.load('labels/'+name+'.yaw.npy')][:1])
    row=dict(id=name,skill=r['skill'],pred={})
    for s in emb:
        x=inputs(z,emb[s],state,torch.tensor(a['remaining'][:1]))
        path,w,v,stop,e=net(*x)
        row['pred'][s]=[float(w[0]),float(path[0,-1,1])]
    rows.append(row)
json.dump(rows,open('unseen.json','w'),ensure_ascii=False)
for a,b in pairs:
 x,y=np.array([[r['pred'][s][0] for r in rows] for s in (a,b)])
 print(a,(x>y).sum(),((x>0)&(y<0)).sum(),np.mean(x-y))
