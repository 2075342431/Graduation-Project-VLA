from server import *
d=Driver()
sets=[
 ['不要右转，请左转','Turn left, not right.','Instead of turning right, turn left.','别直行，往左拐'],
 ['别左转，往右转','Turn right, not left.','Instead of turning left, turn right.','不要直走，向右拐'],
 ['不要左转，直行一米半','Drive forward 1.5 meters without turning right.','Go straight for 1.5 meters, no left turn.','直行一米半，不要右拐'],
 ['不要右转，立即停车','别再向左转了，刹车','停车，不要往前开','不要直走，立刻停车','Do not turn right. Stop now.','Stop now, do not turn left.','Brake instead of turning right.','Halt immediately without turning left.','Stop the vehicle right this second.','Bring this vehicle to rest right away.','请立即把车停下来','赶快踩刹车停住']]
rows=[]
for i,g in enumerate(sets):
 for s in g:
    d.begin('audit',s)
    a=np.load('C03.npz')
    p,_=d.step(a['frames'][0,:3],a['state'][0].tolist(),0.,False)
    rows.append([s,i,p['intent'],*decode(p)])
print([r for r in rows if r[1]!=r[2]])
Path('stress.json').write_text(json.dumps(rows,ensure_ascii=False))
