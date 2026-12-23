"""核对每个源样本和版本索引，使用硬链接组织可直接读取的目录。"""
from pathlib import Path
import os,csv,json,hashlib,collections
from freeze import sha,dest,src,out
from vla.data.omnivla_contract import load_omnivla_sample_npz
v=json.loads((dest/'version.json').read_text())
for file,digest in v['hashes'].items():assert sha(dest/file)==digest
def read(name):
    return list(csv.DictReader((dest/(name+'.csv')).open(encoding='utf-8-sig')))
def link(path,folder):
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/path.name
    if target.exists():assert path.samefile(target)
    else:os.link(path,target)
for name in ['train','val','balanced']:
    rows=read(name)
    for line in rows:
        p=Path(line['path'])
        assert sha(p)==line['sha256']
        if name!='balanced':
            sample,im=load_omnivla_sample_npz(p)
            assert sample.target_frame_index==sample.frame_index+8
            assert sample.metadata['split']==name and abs(sample.metadata['target_time']-sample.metadata['observation_time']-4)<1e-6
        link(p,dest/'samples'/name)
    assert len(list((dest/'samples'/name).glob('*.npz')))==len(rows)
for row in read('episodes'):
    path=Path(row['path'])
    assert sha(path)==row['sha256']
    link(path,dest/'episodes')
    if row['success']=='False':link(path,dest/'quarantine')
a=read('stratified_order')
assert len({r['file'] for r in a})==3644
deficits=collections.Counter()
for r in a:deficits[r['skill']]+=float(r['weight'])
print('per-skill weight',deficits)
print('verified',dest)
