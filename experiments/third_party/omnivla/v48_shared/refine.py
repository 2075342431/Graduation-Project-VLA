from server import *
from cache import groups
from phrases import val
torch.manual_seed(480)
enc=Encoder()
c=torch.load('best.pt',map_location='cpu',weights_only=True)
net=Shared(c['n'])
net.load_state_dict(c['params'])
net.eval()
features=torch.load('language.pt',weights_only=True)
extra=[
 ['Take a left right away.','Turn left immediately.','Turn left right now.'],
 ['Go to the right now.','Steer right immediately.','Turn right and stop.'],
 ['Drive straight right away.','Proceed straight now.','Go forward right now.'],
 ['Stop right away.','Hit the brakes right now.','Brake right away.','Stop right now.','Use the brakes right away.','Please apply the brakes immediately.']]
probe=['Apply the brakes.','Apply the brakes immediately.','Apply the brakes right away.','Apply the brakes right now.','Turn right now.','Turn right immediately.']
fresh=['Please brake right this instant.','Engage the brakes right away.','Halt the vehicle right now.','Stop moving at once.','Turn to your right at once.','Please steer to the right now.','Make a left turn right away.','Drive straight right now.']
texts=sum(extra,[])+probe+fresh+sum(test,[])
for s in texts:features[s]=sentence(enc,s)
def log():
 for s in probe+fresh+sum(test,[]):
    print(s,int(net.lang(features[s]*24).argmax()))
print('original');log()
old=net.lang.weight.detach().clone()
opt=torch.optim.AdamW(net.lang.parameters(),lr=.001,weight_decay=0.)
sets=[g+(extra[k]*4 if k<4 else []) for k,g in enumerate(groups)]
xs=torch.stack([features[s] for g in sets for s in g])
ys=torch.tensor([i for i,g in enumerate(sets) for s in g])
for i in range(120):
    loss=F.cross_entropy(net.lang(xs*24),ys)+.01*((net.lang.weight-old)**2).sum()
    opt.zero_grad();loss.backward();opt.step()
print('candidate');log()
c['params']=net.state_dict()
torch.save(c,'candidate.pt')
