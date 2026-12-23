"""仿真本地文件通道。任务编号、仿真时间只用于会话隔离与记录。"""
import json,os,time
from pathlib import Path
import numpy as np
import torch
from encode import Encoder,sentence
from policy import decode
from shared import Shared
from feedback import Feedback
from vla.mapless.model import TemporalPolicy


@torch.no_grad()
def run():
    motion=os.getenv('MOTION')=='1'
    paired=os.getenv('PAIRED')=='1'
    if paired:
        from vla.mapless.distance import DistanceHead
        distance=DistanceHead().eval()
        distance.load_state_dict(torch.load('distance.pt',weights_only=True))
    if motion:
        from vla.mapless.model import MotionMemory
        estimator=MotionMemory().eval()
        checkpoint=torch.load('../motion.pt',weights_only=True)
        estimator.load_state_dict(checkpoint['params'])
        lengths=checkpoint['lengths']
    model=torch.load('../'+('gru' if motion else Path.cwd().name)+'.pt',map_location='cpu',weights_only=True)
    policy=TemporalPolicy(Shared(8192),model['recurrent'])
    policy.load_state_dict(model['params'])
    policy.eval()
    enc=Encoder()
    Path('ready').touch()
    start=time.monotonic()
    while not Path('done').exists() and time.monotonic()-start<240:
        if not Path('req').exists():
            time.sleep(.005)
            continue
        key,phrase,velocity,stamp,_=json.loads(Path('req').read_text())
        Path('req').unlink()
        assert len(velocity)==2
        if motion:
            velocity,samples=velocity
            assert len(velocity)==2 and len(samples)==(30 if stamp else 0)
            if not stamp:relative=torch.zeros(1,2)
            else:relative=estimator(torch.Tensor([samples]),relative)
        if stamp==0:
            state=None
            previous=(0.,0.)
            text=sentence(enc,phrase)[None]
            if paired:
                target=distance([phrase])[0]
            monitor=Feedback(key,phrase)
        assert monitor.task_id==key
        images=enc.image(np.load('obs.npy'))[None,None]
        views,language=policy.encode(images,text)
        old_history=torch.zeros(1,384) if state is None else state[1].flip(1).flatten(1)
        out,state=policy(views,language,torch.tensor([[velocity]]),
                         torch.tensor([[previous]]),state)
        if motion:
            # 用时序运动估计替代进度，保留 GRU 意图、三视角和历史前视。
            local=torch.cat((views[:,0].flatten(1),old_history),1)
            # 农业命令使用固定技能长度先验，按意图分布选取。
            intent=out['intent'][0].softmax(-1)
            length=intent @ lengths
            if paired:
                intent=torch.zeros_like(intent)
                intent[:,4]=1  # 固定跟行技能，只测语言距离条件
                length=target
            progress=intent[:,:4].sum()*relative[:,1]+intent[:,4:].sum()*(length-relative[:,1]).clamp(-.5,2.)
            estimate=torch.stack((relative[:,0],progress),1)
            task=torch.cat((intent*5,torch.Tensor([velocity])*4,estimate*4),1)
            fused=policy.driver.fuse(torch.cat((local,task),1))
            out['speed'],out['stop']=policy.driver.speed(task).unbind(1)
            out['angular']=policy.driver.turn(fused)
            out['path']=policy.driver.path(fused).reshape(1,1,8,5)
            out['motion']=estimate[:,None]
        pred=dict(intent=int(out['intent'].argmax()),speed=out['speed'].item(),
                  angular=out['angular'].item(),stop=out['stop'].sigmoid().item(),
                  path=out['path'][0,0].tolist(),estimate=out['motion'][0,0].tolist())
        if paired:
            pred.update(intent=4,language_distance=target.item())
        previous=decode(pred)
        status=monitor.observe(stamp,*velocity,command=previous,prediction=pred)
        pred['status']=status['status']
        Path('answer').write_text(json.dumps(pred,allow_nan=False))
        os.replace('answer','res')
        start=time.monotonic()

if __name__=='__main__':
    run()
