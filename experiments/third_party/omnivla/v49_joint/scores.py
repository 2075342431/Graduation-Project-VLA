from pathlib import Path
import json,numpy as np
for base,name in [('../v48_shared_1222','old'),('.','new')]:
 out={}
 for f in Path(base).glob('C??3.json'):
  a=json.load(open(f));out[a['id']]=[a['skill'],a['status'],a['trace'][-1][7],a['trace'][-1][8],a['peak']]
 for f in Path(base).glob('C??.npz'):
  a=np.load(f);out[f.stem+'s']=['short',str(a['status']),float(a['track'][:,6].max()),float(a['track'][-1,7]),float(a['peak'])]
 assert len(out)==76
 json.dump(out,open(name+'.json','w'))
