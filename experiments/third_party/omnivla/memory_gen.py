from pathlib import Path
s=Path('scripts/language_probe.py').read_text()
s=s.replace('    from vision import call','''    from concurrent.futures import ThreadPoolExecutor
    from recall import decide,encode
    worker=ThreadPoolExecutor(1)
    pending=None
    target=None
    requested=0
    review=0''')
s=s[:s.index('            elif t_now>=1.5 and t_now-last')]+'''            elif t_now>=1.5:
                if pending is None and t_now-last>=6:
                    requested=t_now
                    data=frame.read_bytes()
                    pending=worker.submit(decide,phase,history[-2:],data,instruction)
                    history.append(encode(data))
                    last=t_now
                if pending and (pending.done() or not instruction or t_now-requested>=2):
                    try:
                        event,img=pending.result(timeout=50)
                        event.update(requested=requested,applied=t_now)
                        ans=event['answer']
                        assert ans['action'] in ('continue','advance','stop')
                        assert isinstance(ans['instruction'],str)
                        if ans['action']=='advance':
                            if phase==5:stopping=True
                            else:phase+=1
                        if ans['action']=='stop':stopping=True
                        instruction=ans['instruction']
                        review+=1
                        target=outdir/f'memory{review}.jpg'
                        target.write_bytes(img)
                    except Exception as e:
                        event=dict(error=type(e).__name__,code=getattr(e,'code',None))
                        status='cloud_error'
                    pending=None
''' +s[s.index('            if not stopping and t_now>=1.5'):]
s=s.replace('language.sock','dual.sock').replace('frame=str(frame),instruction=instruction','frame=str(frame),target=str(target),instruction=instruction').replace('stage=stages[phase],event=event','stage=stages[phase],event=event,target=target.name if target else None,pending=pending is not None')
Path('scripts/memory_probe.py').write_text(s)
