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
