from pathlib import Path
import numpy as np, torch,json
from PIL import Image
from v4_train import _setup_model
class Encoder:
 def __init__(self):
    _,_,_,_,v,_,_,_,_,_,self.proc=_setup_model(8)
    self.vision=v.vision_backbone.eval()
    self.vision.set_num_images_in_input(1)
    self.text=v.language_model.get_decoder().eval()
 @torch.no_grad()
 def image(self,frames):
    x=torch.stack([self.proc.image_processor.apply_transform(Image.fromarray(f)) for f in frames]).cuda().bfloat16()
    y=self.vision(x).float()
    n=int(y.size(1)**.5)
    return torch.nn.functional.adaptive_avg_pool2d(y.transpose(1,2).reshape(len(y),-1,n,n),(2,3)).transpose(1,2).half().cpu()
 @torch.no_grad()
 def language(self,s):
    ids=self.proc.tokenizer(s,return_tensors='pt').input_ids.cuda()
    return self.text(input_ids=ids,use_cache=False).last_hidden_state[0,1:].float().mean(0).cpu()
@torch.no_grad()
def sentence(enc,s):
    ids=enc.proc.tokenizer(s,return_tensors='pt').input_ids.cuda()
    tok=enc.text.get_input_embeddings()(ids)[0,1:].float().mean(0).cpu()
    return torch.cat([torch.nn.functional.normalize(x,dim=0) for x in (tok,enc.language(s))])
if __name__=='__main__':
 from phrases import train,val
 enc=Encoder()
 torch.save(torch.stack([sentence(enc,s) for s in sum(train,[])+val]),'texts.pt')
 import time
 for l,n in [('A',8),('B',2)]:
    for i in range(n):
        for k in range(4):
            uid=f'{l}{i}{k}'
            while not Path(uid+'.npz').exists():time.sleep(2)
            a=np.load(uid+'.npz')
            if str(a['status'])!='success':continue
            if Path(uid+'.pt').exists():continue
            f=a['frames'][:,:3].reshape(-1,224,224,3)
            z=torch.cat([enc.image(c) for c in np.array_split(f,(len(f)+11)//12)])
            z=z.mean((1,3)).view(-1,3,2176)
            torch.save(z,uid+'.pt')
            print(uid,z.shape)
