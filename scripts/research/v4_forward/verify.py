"""按下载时保存的清单核验上游权重，并保存复现实验依赖的摘要。"""
import hashlib,json
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parents[2]
env=root/'data/omnivla'
up=root/'third_party/OmniVLA'
manifest=json.loads((env/'manifest.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):h.update(block)
    return h.hexdigest()
files={}
for e in manifest['siblings']:
    n=e['rfilename']
    if n.startswith(('model-','action_head','proprio_projector')):
        p=env/'omnivla-original'/n
        files[str(p)]=sha(p)
        assert files[str(p)]==e['lfs']['sha256']
assert len(files)==6
for p in [env/f for f in ['load.py','v4_train.py','decode.py','adapters_v4.py','v4_real/result_ab_holdout/best.pt','omnivla-original/preprocessor_config.json','omnivla-original/config.json']]+[up/f for f in ['inference/run_omnivla.py','prismatic/extern/hf/modeling_prismatic.py','prismatic/models/action_heads.py','vla-scripts/train_omnivla.py']]:
    files[str(p)]=sha(p)
assert files[str(env/'v4_real/result_ab_holdout/best.pt')]=='ad30d65b7d5e8b4a467fec1df7260f5602fddfe91b8f331c61f51826a3a28c23'
src=out/'prev' if (out/'prev/predictions.jsonl').is_file() else out.parent/'v4_dataset10_ikdp8fds'
for p in [src/'predictions.jsonl',src/'v1.0/val.csv',src/'v1.0/goals.csv']:
    files[str(p)]=sha(p)
(out/'hashes.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in files.items()))
print(manifest['sha'],'six weights verified')
