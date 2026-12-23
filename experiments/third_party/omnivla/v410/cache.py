from encode import Encoder,sentence
import numpy as np, torch
from pathlib import Path
from phrases import train,val,test
from policy import instruction
lanes=[instruction('straight',0),instruction('entry',0),instruction('turn',-90),instruction('turn',90)]
extra=[['左拐九十度再停稳','往左转弯然后停车','turn to the left and stop','make a left and halt'],
       ['右拐九十度再停稳','往右转弯然后停车','turn to the right and stop','make a right and halt'],
       ['向前行驶一米半并停车','沿直线开1.5米再停','drive ahead 1.5 meters and halt','advance 1.5 m then stop'],
       ['踩下刹车','请紧急制动','apply brakes immediately','use the brakes now']]
groups=[a+b for a,b in zip(train,extra)]+[[s] for s in lanes]
for i,verbs in enumerate([
 ['Turn left','Steer left','Take a left','Make a left turn'],
 ['Turn right','Steer right','Take a right','Make a right turn'],
 ['Drive straight','Proceed forward','Go straight','Move forward'],
 ['Halt','Stop','Brake','Hit the brakes','Stop the vehicle','Use the brakes','Bring the car to a stop']]):
 groups[i]+=[v+' '+suffix+'.' for v in verbs for suffix in ('right away','right now','immediately','at once')]
groups[4]+= ['沿果园通道行驶，到指定位置停稳','Follow this row and halt at the target.']
groups[5]+= ['进入果园通道，回正后在目标处停车','Enter the row and stop at the target.']
for i,d in enumerate(['left','right']):
 groups[6+i]+=['向'+('左','右')[i]+'转入果园通道并在指定位置停车','Turn '+d+' into the row and halt at the target.']
probes=[['Turn left without delay.','Make a left turn right away, please.','现在就朝左转过去'],
 ['Turn to your right at once.','Please steer to the right now.','立刻往右边拐'],
 ['Drive forward for 1.5 m right away.','Go straight ahead for a meter and a half.','马上往前走一米半'],
 ['Please brake right this instant.','Engage the brakes right away.','Halt the vehicle right now.','Stop moving at once.','Apply the brakes right now.','Please halt right away.','立刻把车刹停','现在就停车别动']]
if __name__=='__main__':
 import time,os
 assert not set(sum(groups,[]))&set(sum(test,[])+val+sum(probes,[]))
 enc=Encoder()
 torch.save({s:sentence(enc,s) for s in set(sum(groups,[])+val+sum(test,[])+sum(probes,[]))},'language.pt')
 seen=set()
 while len(seen)<320:
    for file in sorted(set(Path('raw').glob('*.npz'))-seen):
        seen.add(file)
        dst=Path('features')/(file.stem+'.pt')
        a=np.load(file)
        if dst.exists() or str(a['status'])!='success':continue
        frames=a['frames'][:,:3].reshape(-1,224,224,3)
        x=torch.cat([enc.image(f) for f in np.array_split(frames,(len(frames)+11)//12)])
        torch.save(x.view(-1,3,2,2176,3),'tmp.pt')
        os.replace('tmp.pt',dst)
        print(file.stem)
    time.sleep(4)
