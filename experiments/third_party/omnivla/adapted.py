from load import r,root
import math,json,time,socket,os
import numpy as np
from PIL import Image
r.pose_goal=False;r.lan_prompt=True
r.satellite=r.image_goal=False
cfg=r.InferenceConfig()
cfg.vla_path=str(root/'omnivla-original')
vla,head,projector,device,patches,tokenizer,processor=r.define_model(cfg)
vla.eval();head.eval();projector.eval()
from adapters import attach
mods=attach(vla,head)
mods.load_state_dict(r.torch.load(root.joinpath("experts").read_text().strip()+"/best.pt",weights_only=True))
blank=Image.new('RGB',(224,224))
model=r.Inference('.', 'xxxx',None,0,blank,tokenizer,processor)
@r.torch.inference_mode()
def branch(img,instruction,target,lang):
    r.lan_prompt=lang;r.image_goal=not lang
    goal=np.zeros(4)
    batch=model.data_transformer_omnivla(img,instruction,target,goal,r.PurePromptBuilder,tokenizer,processor)
    actions,mode=model.run_forward_pass(vla,head,None,projector,batch,tokenizer,device,True,False,False,patches,False,mode='train')
    a=actions[0].float().cpu().numpy()
    assert np.isfinite(a).all() and mode.item()==(7 if lang else 6)
    return a
def infer(img,instruction,target):
    l=branch(img,instruction,blank,True)
    g=branch(img,"xxxx",target,False)
    a=.5*l+.5*g
    dx,dy,hx,hy=a[4]
    v=np.clip(.3*dx,0,.5)
    w=np.clip(3*math.atan(dy/dx) if abs(dx)>1e-8 else 3*math.atan2(hy,hx),-1,1)
    scale=max(1.,v/.3,abs(w)/.3)
    return dict(v=float(v/scale),w=float(w/scale),wp=a.tolist(),language=l.tolist(),image=g.tolist(),received=instruction)
print('warmup',infer(blank,'exit the garage',blank))
sock=socket.socket(socket.AF_UNIX)
path=str(root/'dual.sock')
if os.path.exists(path):os.unlink(path)
sock.bind(path);os.chmod(path,0o600);sock.listen()
print('READY')
while True:
    conn,_=sock.accept()
    with conn:
        q=json.loads(conn.makefile('rb').readline())
        start=time.perf_counter()
        with Image.open(q['frame']) as im:ans=infer(im.convert('RGB'),q['instruction'],Image.open(q['target']).convert('RGB'))
        ans['seconds']=time.perf_counter()-start
        conn.sendall(json.dumps(ans).encode()+b'\n')
