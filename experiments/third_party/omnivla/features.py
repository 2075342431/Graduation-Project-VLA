from PIL import Image
from field import *
import torch,torchvision as tv
torch.set_num_threads(3)
net=tv.models.resnet18(weights=tv.models.ResNet18_Weights.DEFAULT).eval()
net=torch.nn.Sequential(*list(net.children())[:-1])
def vec(path):
    x=np.asarray(Image.open(path).convert('RGB').resize((160,128)),float)/255
    with torch.no_grad():return torch.nn.functional.normalize(net(torch.tensor((x-[.485,.456,.406])/[.229,.224,.225],dtype=torch.float32).permute(2,0,1)[None]).flatten(1))[0]
records=json.load(open(mem/'index.json'))
bank=torch.stack([vec(mem/r['frame']) for r in records])
def distance(p):return (1-bank@vec(p)).numpy()
if __name__=='__main__':
    from reloc import Reloc
    d=root/'cloud/mission';s=Reloc('mission');last=None;old=[];new=[]
    for r in map(json.loads,open(d/'trace.jsonl')):
        x,y,h=r['match']['odom']
        if last:
            angle=r['yaw']-h;s.x+=(x-last[0])*math.cos(angle)-(y-last[1])*math.sin(angle);s.y+=(y-last[1])*math.cos(angle)+(x-last[0])*math.sin(angle);s.yaw=r['yaw']
        else:s.x,s.y,s.yaw=x,y,h
        last=x,y,h
        s.update(distance(d/r['frame']))
        old.append(math.hypot(x-r['x'],y-r['y']));new.append(math.hypot(s.x-r['x'],s.y-r['y']))
    print(len(old),np.mean(old),np.mean(new),old[-1],new[-1])
