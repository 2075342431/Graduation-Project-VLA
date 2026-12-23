"""生成中距和固定终点样本，保留短距原始动作，排除验证集新目标图近重复。"""
from freeze import *
from vla.data.episode_contract import load_episode
from itertools import groupby
def run():
    index=[]
    with (dest/'goals.csv').open(encoding='utf-8-sig') as fp:
        tasks=csv.DictReader(fp)
        for uid,g in groupby(tasks,lambda r:r['id']):
            ep=load_episode(dest/'episodes'/(uid+'.h5'))
            for j in g:
                if j['cross']=='True':continue
                split,goal,i,k=j['split'],j['goal'],int(j['frame']),int(j['target'])
                original=dest/'samples'/split/j['file']
                path=original
                if goal!='short':
                    path=dest/goal/split/j['file']
                    path.parent.mkdir(exist_ok=True,parents=True)
                    if not path.exists():
                        sample=build_omnivla_samples(ep,frame_indices=[i],target_frame_index=k)[0]
                        tmp=path.with_suffix('.pending.npz')
                        export_omnivla_sample_npz(sample,tmp)
                        tmp.replace(path)
                    v,images=load_omnivla_sample_npz(path)
                    with np.load(original,allow_pickle=False) as old:
                        assert np.array_equal(v.actions,old['actions'])
                        assert old['current_front_jpeg'].tobytes()==images['current_front']
                    assert v.frame_index==i and v.target_frame_index==k
                    assert hashlib.sha256(images['target_front']).hexdigest()==j['target_sha256']
                index.append(dict(**j,relative_path=str(path.relative_to(dest)),sha256=sha(path)))
    write('variants',index)
    print(collections.Counter((j['split'],j['goal']) for j in index))
if __name__=='__main__':run()
