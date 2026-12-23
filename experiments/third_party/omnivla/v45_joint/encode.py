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
if __name__=='__main__':
 enc=Encoder()
 Path('features').mkdir(exist_ok=True)
 texts={}
 for row in map(json.loads,open('manifest.jsonl')):
    name=row['id']
    dest=Path('features',name+'.pt')
    lang=row['instruction']
    if lang not in texts:texts[lang]=enc.language(lang)
    if dest.exists():continue
    frames=np.load('labels/'+name+'.npz')['frames'].reshape(-1,224,224,3)
    z=torch.cat([enc.image(torch.as_tensor(chunk).numpy()) for chunk in np.array_split(frames,(len(frames)+23)//24)])
    assert torch.isfinite(z).all()
    torch.save(z.reshape(-1,3,*z.shape[1:]),dest.with_suffix('.tmp'))
    dest.with_suffix('.tmp').replace(dest)
    print(name,z.shape)
 torch.save(texts,'text.pt')
