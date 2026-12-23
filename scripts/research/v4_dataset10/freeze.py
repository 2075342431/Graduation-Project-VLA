"""只读源批次，生成版本索引、分层权重与三种目标的配对清单。"""
import csv,hashlib,json,shutil,collections,math,random
from pathlib import Path
import h5py,numpy as np
from vla.data.omnivla_contract import build_omnivla_samples,export_omnivla_sample_npz,load_omnivla_sample_npz,validate_split_disjointness
out=Path(__file__).resolve().parent
src=out.parent/'v4_bulk_xv5h9a9b'
dest=out/'v1.0'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):
    with (src/'result'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def build():
    dest.mkdir(exist_ok=True)
    episodes=json.loads((src/'result/episodes.json').read_text())
    assert len(episodes)==200 and all(e['lane']!='lane_05' and e['id'][0] in 'AB' for e in episodes)
    frames={(r['id'],int(r['frame'])):r for r in read('frames.csv')}
    samples=read('samples.csv')
    pools={'train':[],'val':[]}
    jobs=[]
    for e in episodes:
        path=Path(e['path'])
        assert sha(path)==e['sha256']
        uid=e['id']
        with h5py.File(path) as f:
            pose=f['odom_at_img'][:]; t=f['t'][:]; cmd=f['cmd_at_img'][:]; end=len(t)-1
            for r in samples:
                if r['id']!=uid or r['keep']!='full':continue
                i=int(r['frame'])
                file=src/'result'/r['split']/r['file']
                assert e['success'] and e['split']==r['split']
                v,ims=load_omnivla_sample_npz(file)
                assert v.frame_index==i and Path(v.episode_path)==path and v.target_frame_index==int(r['target'])
                r.update(source_target=v.target_frame_index,source_file=r['file'])
                if v.target_frame_index!=i+8:
                    assert v.target_frame_index==i+9 and abs(t[i+8]-t[i]-4)<1e-6
                    if r['balanced']=='True':assert file.samefile(src/'result/balanced'/r['file'])
                    fixed=build_omnivla_samples(path,frame_indices=[i],target_frame_index=i+8)[0]
                    assert np.array_equal(fixed.actions,v.actions)
                    file=dest/'fixes'/r['file']
                    file.parent.mkdir(exist_ok=True)
                    if not file.exists():export_omnivla_sample_npz(fixed,file)
                    v,ims=load_omnivla_sample_npz(file)
                    r.update(target=i+8,goal_m=float(np.linalg.norm(v.goal_pose[:2]))*.1)
                    print("aligned",file.name,frames[uid,i+8]['near_cross'])
                elif r['balanced']=='True':assert file.samefile(src/'result/balanced'/r['file'])
                assert v.target_frame_index==i+8
                assert abs(float(v.actions[-1,1])*.1-float(r['y']))<1e-5
                pools[r['split']].append(v)
                for key,index in [('current_front',i),('target_front',i+8)]:
                    assert hashlib.sha256(ims[key]).hexdigest()==frames[uid,index]['front_sha']
                cte=float(f['cte'][i]); yaw=math.degrees(float(f['heading_err'][i]))
                level=max(abs(cte)/.1,abs(yaw)/5)
                r.update(path=str(file),sha256=sha(file),cte_m=cte,yaw_deg=yaw,
                         deviation='low' if level<1 else 'mid' if level<2 else 'high',weight=0.)
                for goal,k in [('short',i+8),('medium',i+20),('fixed',end)]:
                    if k>end:continue
                    frame=frames[uid,k]
                    assert frame['ok']=='True' and frame['contact']=='False'
                    jpg=f'{uid}_{k:03}.jpg'
                    if uid[0]=='B':
                        target=out/'targets'/jpg
                        target.parent.mkdir(exist_ok=True)
                        target.write_bytes(f['rgb_jpeg'][k].tobytes())
                        assert sha(target)==frame['front_sha']
                    jobs.append(dict(file=file.name,id=uid,split=r['split'],skill=e['skill'],frame=i,
                      goal=goal,target=k,offset=round(float(t[k]-t[i]),3),distance=math.dist(pose[i,:2],pose[k,:2]),
                      cross=frame['near_cross'],target_sha256=frame['front_sha'],jpg=jpg,cmd_w=float(cmd[i,1]),
                      cte=cte,yaw=yaw,actual=r['actual']))
    check=validate_split_disjointness(pools['train'],pools['val'])
    train=[r for r in samples if r['keep']=='full' and r['split']=='train']
    val=[r for r in samples if r['keep']=='full' and r['split']=='val']
    assert (len(train),len(val))==(3644,514)
    counts=collections.Counter((r['skill'],r['actual'],r['deviation']) for r in train)
    # 技能等权，技能内方向等权，方向内偏差层按样本数平方根分配
    for r in train:
        sk,dr,lv=r['skill'],r['actual'],r['deviation']
        n=counts[sk,dr,lv]
        dirs=set(d for s,d,l in counts if s==sk)
        mass=sum(math.sqrt(n0) for (s,d,l),n0 in counts.items() if (s,d)==(sk,dr))
        r['weight']=1/(6*len(dirs)*mass*math.sqrt(n))
    assert abs(sum(r['weight'] for r in train)-1)<1e-7
    balanced=[r for r in train if r['balanced']=='True']
    assert collections.Counter(r['actual'] for r in balanced)==dict.fromkeys('LSR',677)
    rng=random.Random(20261221)
    order=sorted(train,key=lambda r:-math.log(1-rng.random())/r['weight'])
    for name,rows in [('train',train),('val',val),('balanced',balanced),('stratified_order',order),
                      ('goals',jobs),('failures',[e for e in episodes if not e['success']]),
                      ('excluded',[r for r in samples if r['keep']!='full'])]:
        write(name,rows)
    for k in ['frames','episodes','samples']:shutil.copyfile(src/'result'/(k+'.csv'),dest/(k+'.csv'))
    meta=dict(version='V4 Dataset v1.0',source=str(src),raw=len(episodes),train=len(train),val=len(val),
              balanced=len(balanced),failed=sum(not e['success'] for e in episodes),
              validation_goals=collections.Counter(j['goal'] for j in jobs if j['split']=='val'),
              near_cross=collections.Counter(j['goal'] for j in jobs if j['split']=='val' and j['cross']=='True'),
              checked=check['checked'],hashes={p.name:sha(p) for p in sorted(dest.glob('*.csv'))})
    (dest/'version.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':build()
