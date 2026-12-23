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
if __name__=='__main__':
 assert not set(sum(groups,[]))&set(sum(test,[])+val)
 enc=Encoder()
 torch.save({s:sentence(enc,s) for s in sum(groups,[])+val},'language.pt')
 for file in sorted(Path('../v46_lang_1222').glob('[AB]??.npz')):
    frames=np.load(file)['frames'][:,:3].reshape(-1,224,224,3)
    x=torch.cat([enc.image(f) for f in np.array_split(frames,(len(frames)+15)//16)])
    torch.save(x.view(-1,3,2,2176,3),file.stem+'.pt')
    print(file.stem)
