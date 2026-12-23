from joint import *
from policy import instruction
torch.set_num_threads(2)
c=torch.load('best.pt',weights_only=True,map_location='cpu')
net=Joint(c['dim'])
net.load_state_dict(c['model'])
net.eval()
text=torch.load('text.pt',weights_only=True)
rows=[]
with torch.inference_mode():
 for r in map(json.loads,open('manifest.jsonl')):
    if r['split']!='val':continue
    name=r['id']
    a=np.load('labels/'+name+'.npz')
    z=torch.load('features/'+name+'.pt',weights_only=True)
    state=torch.tensor(np.c_[a['state'],np.load('labels/'+name+'.yaw.npy')])
    d=dict(id=name,skill=r['skill'],lang=r['instruction'])
    for label,angle in [('left',-90),('right',90)]:
        x=inputs(z,text[instruction('turn',angle)],state,torch.tensor(a['remaining']))
        path,w,v,s,e=net(*x)
        d[label]=[float(w[0]),float(path[0,-1,1]),float(v[0])]
    rows.append(d)
json.dump(rows,open('probe.json','w'))
for group in [rows,[r for r in rows if r['skill']=='turn']]:
 for j in [0,1]:
    x,y=np.array([[r[k][j] for r in group] for k in ('left','right')])
    print(len(x),j,(x>y).sum(),((x>0)&(y<0)).sum(),np.mean(x-y))
for r in group:print(r['id'],r['left'][:2],r['right'][:2])
