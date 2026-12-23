import math,json
d=json.load(open('payload.json'))['cases']['retry']
prev=json.load(open('../p2var/payload.json'))['cases']
def pose(c,t):return min(c['path'],key=lambda p:abs(p[0]-t))[1:]
out=[]
for t,img in [d['frames'][i] for i in [-12,-6,-1]]:
 x,y,a=pose(d,t)
 opts=[]
 for k,c in prev.items():
    if c['score']['status']!='succeeded':continue
    for u,ref in c['frames']:
        X,Y,A=pose(c,u)
        gap=math.hypot(x-X,y-Y);yaw=abs(math.remainder(A-a,math.tau))
        if gap<1.2 and yaw<.65:opts.append((gap+yaw*2,k,u,gap,yaw,ref))
 if opts:
    _,k,u,gap,yaw,ref=min(opts)
    out.append(dict(t=t,case=k,u=u,gap=gap,yaw=yaw,image=img,ref=ref))
print(len(out))
json.dump(out,open('pairs.json','w'))
