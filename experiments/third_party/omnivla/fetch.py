import json,hashlib,subprocess,concurrent.futures as cf,pathlib
m=json.load(open('manifest.json'))
def fetch(f):
 p=pathlib.Path('omnivla-original')/f['rfilename']
 if p.exists():return
 p.parent.mkdir(exist_ok=True)
 t=str(p)+'.part'
 for ref in [m['sha'],'main']:
  if subprocess.call(['curl','-fsSL','--connect-timeout','15','--speed-limit','1000','--speed-time','45','--retry','2','-C','-','-o',t,'https://hf-mirror.com/NHirose/omnivla-original/resolve/'+ref+'/'+f['rfilename']]):continue
  if pathlib.Path(t).stat().st_size!=f['size']:continue
  if 'lfs' in f:
   h=hashlib.sha256()
   with open(t,'rb') as a:
    for data in iter(lambda:a.read(4194304),b''):h.update(data)
   if h.hexdigest()!=f['lfs']['sha256']:continue
  elif hashlib.sha1(('blob %d\0'%f['size']).encode()+open(t,'rb').read()).hexdigest()!=f['blobId']:continue
  pathlib.Path(t).rename(p);print('ok',p,flush=True);return
 print('FAIL',p,flush=True)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(fetch,sorted(m['siblings'],key=lambda f:-f['size'])))
