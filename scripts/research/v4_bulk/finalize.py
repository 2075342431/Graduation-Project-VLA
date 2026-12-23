"""使用前视图灰度距离筛查重复和跨集相似，汇总完整集与无放回均衡清单。"""
import csv,collections,os,sys,random
from audit import root,qa,json,np,dump,sha,h5py
from vla.data.omnivla_contract import validate_split_disjointness,load_omnivla_sample_npz

partial='--preview' in sys.argv
data=[json.loads(p.read_text()) for p in sorted(qa.glob('*.json'))]
from geometry import screen
for d in data: screen(root,d['episode'],d['frames'],d['samples'])
episodes=[d['episode'] for d in data]
E={r['id']:r for r in episodes}
frames=[r for d in data for r in d['frames']]
samples=[r for d in data for r in d['samples']]
F={(f['id'],f['frame']):f for f in frames}
output=root/('preview' if partial else 'result')
output.mkdir(exist_ok=True)
if not partial:
    assert len(E)==len(episodes)==200 and sum(r['split']=='train' for r in episodes)==160
    assert len({r['trajectory'] for r in episodes})==200
    for r in episodes:
        assert sha((root/'episodes'/(r['id']+'.h5')).read_bytes())==r['sha256']
def write(name,rows):
    with (output/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
def count(rows,k):return dict(collections.Counter(r[k] for r in rows))

X=np.concatenate([np.load(qa/(r['id']+'.npy'))[:,0] for r in episodes]).astype('float32').reshape(len(frames),-1)
norm=(X*X).sum(1)
na=sum(f['id'][0]=='A' for f in frames)
seen=set()
for start in range(0,len(X),128):
    sl=slice(start,start+128)
    mse=np.maximum(0,(norm[sl,None]+norm-2*X[sl]@X.T)/X.shape[1])
    for j,row in enumerate(mse):
        i=start+j
        f=frames[i]
        prev=row[:i]
        f['exact_repeat']=f['front_sha'] in seen
        seen.add(f['front_sha'])
        f['near_previous']=bool(len(prev) and prev.min()<=64)
        f['near_cross']=bool(i>=na and row[:na].min()<=64)
        f['nearest_A_rmse']=float(np.sqrt(row[:na].min())) if i>=na else ''
        f['nearest_A']=frames[row[:na].argmin()]['id']+'_'+str(frames[row[:na].argmin()]['frame']) if i>=na else ''
        f['index']=i

# 去掉相似的当前前视图，严格过滤 B 当前图和目标图对 A 任一帧的近重复
selected={'train':[],'val':[]}
for s in samples:
    u=s['id']
    a,b=[F[u,s[k]] for k in ('frame','target')]
    s['skill']=E[u]['skill']
    s['keep']=s['initial']
    s['balanced']=False
    if s['reason']: continue
    if a['near_cross'] or b['near_cross']:
        s.update(keep='reject',reason='layout_near')
        continue
    bucket=selected[s['split']]
    i=a['index']
    if bucket and ((norm[bucket]+norm[i]-2*X[bucket]@X[i]).min()<=64*X.shape[1]):
        s.update(keep='reject',reason='repeat')
        continue
    if s['keep']=='full': bucket.append(i)
full=[r for r in samples if r['keep']=='full']
train=[r for r in full if r['split']=='train']
rng=random.Random(20261221)
quota=min(count(train,'actual').get(k,0) for k in 'LSR')
for k in 'LSR':
    by=collections.defaultdict(list)
    for s in train:
        if s['actual']==k: by[s['id']].append(s)
    for seq in by.values():rng.shuffle(seq)
    order=[]
    while len(order)<quota:
        rnd=list(by)
        rng.shuffle(rnd)
        for uid in rnd:
            if by[uid]:order.append(by[uid].pop())
    for s in order[:quota]:s['balanced']=True
for e in episodes:
    z=[s for s in samples if s['id']==e['id']]
    e['windows']=len(z)
    e['full']=sum(s['keep']=='full' for s in z)
    e['recovery']=sum(s['keep']=='recovery' for s in z)
    e['balanced']=sum(s['balanced'] for s in z)
    e['group']='full' if e['full'] else 'recovery' if e['recovery'] else 'reject'
    for k in 'LSR': e[k]=sum(s['keep']=='full' and s['actual']==k for s in z)
    e['why']='|'.join(sorted({s['reason'] for s in z if s['reason']}))
report=dict(root=str(root),episodes=len(episodes),status=count(episodes,'status'),groups=count(episodes,'group'),frames=len(frames),
    cameras=[sum(f['camera'][j]=='1' for f in frames) for j in range(4)],front_repeats=sum(f['exact_repeat'] for f in frames),
    four_repeats=len(frames)-len(set(f['four_sha'] for f in frames)),near=sum(f['near_previous'] for f in frames),
    cross=sum(f['near_cross'] for f in frames),cross_exact=len(set(f['front_sha'] for f in frames[:na])&set(f['front_sha'] for f in frames[na:])),
    cross_four=len(set(f['four_sha'] for f in frames[:na])&set(f['four_sha'] for f in frames[na:])),
    windows=len(samples),loaded=sum(s['loaded'] for s in samples),reasons=count(samples,'reason'),pool=count(samples,'keep'),
    scale_max=max(s['err_m'] for s in samples),yaw_max=max(s['rot_err'] for s in samples),p95grid=np.percentile([s['peak_grid'] for s in full],95),
    max_grid=max(s['peak_grid'] for s in full),balanced=quota*3,balanced_episodes=sum(e['balanced']>0 for e in episodes))
for name in ['train','val']:
    pool=[s for s in samples if s['split']==name]
    kept=[s for s in pool if s['keep']=='full']
    report[name]=dict(raw=count(pool,'actual'),directions=count(kept,'actual'),command=count(kept,'command'),
       near_stop=sum(s['near_stop'] for s in kept),windows=len(pool),keep=len(kept),balanced=sum(s['balanced'] for s in kept))
if not partial:
    check=validate_split_disjointness(*([load_omnivla_sample_npz(root/'raw_npz'/s['file'])[0] for s in full if s['split']==kind] for kind in ('train','val')))
    report['split_check']=check
    for name,rows in [('train',train),('val',[s for s in full if s['split']=='val']),('balanced',[s for s in train if s['balanced']]),('recovery',[s for s in samples if s['keep']=='recovery'])]:
        dest=output/name
        dest.mkdir(exist_ok=True)
        assert set(p.name for p in dest.glob('*.npz'))<={s['file'] for s in rows}
        for s in rows:
            file=dest/s['file']
            source=root/'raw_npz'/s['file']
            if file.exists(): assert file.samefile(source)
            else: os.link(source,file)
write('episodes',episodes)
write('frames',frames)
write('samples',samples)
write('balanced',[s for s in samples if s['balanced']])
dump(output/'summary.json',report)
dump(output/'episodes.json',episodes)
print((output/'summary.json').read_text()[:1600])
