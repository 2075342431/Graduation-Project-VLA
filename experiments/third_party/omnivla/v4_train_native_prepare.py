"""Verify frozen inputs and stage a new training script in a fresh experiment directory."""
from pathlib import Path
import argparse, hashlib, json

ROOT=Path('/workspace/nav-platform/data')
OLD=ROOT/'omnivla/v4_real/result_ab_holdout/best.pt'
EXPECTED='ad30d65b7d5e8b4a467fec1df7260f5602fddfe91b8f331c61f51826a3a28c23'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--test',action='store_true');a=ap.parse_args()
    assert a.out.is_absolute() and a.out.name.startswith('v4_train_native_') and a.out.exists()
    assert (a.out.stat().st_mode & 0o777)==0o755
    assert (a.out/'train.py').is_file() and (a.out/'config.json').is_file()
    assert sha(OLD)==EXPECTED
    version=json.loads((ROOT/'qa/v4_dataset10_ikdp8fds/v1.0/version.json').read_text()); assert version['raw']==200 and version['train']==3644 and version['val']==514
    exp=a.out
    for key,val in version['hashes'].items():
        assert sha(ROOT/'qa/v4_dataset10_ikdp8fds/v1.0'/key)==val,key
    cfg=json.loads((exp/'config.json').read_text())
    tmap={'train.csv':'train','balanced.csv':'balanced'}; assert cfg['train_manifest'] in tmap
    import csv
    with (ROOT/'qa/v4_dataset10_ikdp8fds/v1.0'/cfg['train_manifest']).open(encoding='utf-8-sig') as f:train=list(csv.DictReader(f))
    with (ROOT/'qa/v4_dataset10_ikdp8fds/v1.0/val.csv').open(encoding='utf-8-sig') as f:val=list(csv.DictReader(f))
    assert len(train)==(3644 if cfg['train_manifest']=='train.csv' else 2031) and len(val)==514
    assert not ({r['id'] for r in train}&{r['id'] for r in val})
    assert not ({r['path'] for r in train}&{r['path'] for r in val})
    assert all(r['keep']=='full' and r['loaded']=='True' for r in train+val)
    for row in train+val: assert Path(row['path']).is_file()
    print('inputs_ok',len(train),len(val),'old_sha',sha(OLD),'train_manifest',sha(ROOT/'qa/v4_dataset10_ikdp8fds/v1.0'/cfg['train_manifest']),flush=True)
if __name__=='__main__':main()
