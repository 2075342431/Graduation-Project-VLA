from pathlib import Path
src=Path('data/omnivla/generate.py').read_text()
src=src[:src.index('    goal=')]+"""    import sys,base64
    sys.path.insert(0,'/workspace/nav-platform/data/omnivla')
    from vision import call
    stages=['出库','巡第1行','巡第2行','巡第3行','巡第4行','去北侧谷仓停靠']
    phase=0
    last=-100
    history=[]
    instruction=''
    event=None
    reset_req.update(flag=True,pose=(-14.25,-24.8,math.pi/2))
"""+src[src.index('    stopping=False'):]
src=src[:src.index('            dx,dy=')]+"""            event=None
            pred={}
            if contact_count:status='contact'
            elif scan is None or not np.isfinite(scan).any() or np.nanmin(scan)<.52:status='lidar_guard'
            elif stopping:
                hold=hold+1 if math.hypot(*lv[:2])<.055 and abs(av[2])<.1 else 0
                if hold>=3:status='stop_requested'
            elif t_now>=1.5 and t_now-last>=6:
                prompt='你是农业巡检任务上层。任务依次为'+str(stages)+'。当前阶段'+stages[phase]+'。先离开车库，1号行是最左侧完整果行，两侧有树，勿走左侧外沿。果行按从西向东编号。北侧谷仓绿墙蓝灰顶白窗旁有黄黑杆。按时间顺序看前视图，最后一张为当前。最近判断'+str([h[1] for h in history[-3:]])+'。仅据画面和历史，返回JSON，action取continue或advance(有完成本阶段的证据才进入下一阶段)或stop(到终点或无法安全继续)，reason简短中文证据，instruction给当前需要执行的一个简短英文导航指令，禁止坐标和速度。'
                image=base64.b64encode(frame.read_bytes()).decode()
                try:
                    event=call(prompt,[h[0] for h in history[-2:]]+[image])
                    ans=event['answer']
                    assert ans['action'] in ['advance','continue','stop'] and isinstance(ans['instruction'],str)
                    if ans['action']=='advance':
                        if phase==5:stopping=True
                        else:phase+=1
                    if ans['action']=='stop':stopping=True
                    instruction=ans['instruction']
                    last=t_now
                    history.append((image,ans))
                except Exception as e:
                    event=dict(error=type(e).__name__,code=getattr(e,'code',None))
                    status='cloud_error'
            if not stopping and t_now>=1.5 and status=='timeout':
"""+src[src.index('                with socket.socket'):]
src=src.replace('infer.sock','language.sock').replace('goal=rel','instruction=instruction').replace('dist=distance,rel=rel','stage=stages[phase],event=event,instruction=instruction').replace('omni_probe.py','language_probe.py')
exec(src)
