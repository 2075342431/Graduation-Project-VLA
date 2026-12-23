import json,math,sys
d=json.load(open(sys.argv[1]))
bank=[]
for name,b in d['survey']['landmarks'].items():
 x,y,_=b['center']; views=[]; parks=[]
 for k,c in d['cases'].items():
    s=c['score']
    if s['status']!='succeeded':continue
    if s['destination_prim']==b['prim']:parks.append(s['goal'])
    for t,img in c['frames']:
        _,u,v,a=min(c['path'],key=lambda p:abs(p[0]-t))
        dist=math.hypot(x-u,y-v); angle=abs(math.remainder(math.atan2(y-v,x-u)-a,math.tau))
        if 4<dist<32 and angle<.85:views.append(dict(case=k,t=t,image=img,pose=[u,v,a],distance=dist,angle=angle))
 selected=[]
 for r in sorted(views,key=lambda r:abs(r['distance']-21)+r['angle']*9):
    if all(math.dist(r['pose'][:2],q['pose'][:2])>1.9 for q in selected):selected.append(r)
    if len(selected)==12:break
 bank.append(dict(id=len(bank),name=name,**b,views=selected,park=parks[0] if parks else None))
 print(name,[(r['case'],r['t']) for r in selected])
json.dump(bank,open('bank.json','w'))
