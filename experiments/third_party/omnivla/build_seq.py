from pathlib import Path
s=Path('scripts/omni_probe.py').read_text()
s=s.replace('    goal=(0.,4.,math.pi/2)','''    from sequence import Sequence
    import os
    seq=Sequence()
    variant=os.environ["WEIGHT"]
    dagger=os.environ.get("DAGGER")=="1"
    takeover=False
    lastidx=0
    fail_count=0''').replace('pose=(.26,0.,math.pi/2+.14)','pose=(-14.25,-24.8,math.pi/2)')
s=s.replace('        rot = quat_to_mat(quat)\n        sync_robot_usd','        rot = quat_to_mat(quat)\n        seq.integrate(float(lv[0]*rot[0,0]+lv[1]*rot[1,0]),float(av[2]),sim_dt)\n        sync_robot_usd')
s=s[:s.index('            dx,dy=goal')]+'''            match=seq.query(frame)
            pred={};teacher=None
            ranges=np.asarray(scan) if scan is not None else np.array([])
            valid=ranges[np.isfinite(ranges) & (ranges>0)]
            if contact_count:status="contact"
            elif not valid.size:status="invalid_scan"
            elif valid.min()<.52:status="lidar_guard"
            elif match["gap"]>1.8:status="lost"
            elif match["at_end"] and match["gap"]<.45:stopping=True
            if stopping and math.hypot(*lv[:2])<.055 and abs(av[2])<.1:
                hold+=1
                if hold>=3:status="held"
            else:hold=0
            if not stopping and t_now>=1.5 and status=="timeout":
                with socket.socket(socket.AF_UNIX) as pipe:
                    pipe.settimeout(30)
                    pipe.connect("/workspace/nav-platform/data/omnivla/image.sock")
                    pipe.sendall((json.dumps(dict(frame=str(frame),target=match["target"],variant=variant))+chr(10)).encode())
                    pred=json.loads(pipe.makefile("rb").readline())
                control=(pred["v"],pred["w"])
                if dagger:
                    r=seq.records[match["goal"]]
                    h=math.remainder(math.atan2(r["y"]-pos[1],r["x"]-pos[0])-a,math.tau)
                    if match["gap"]>.4 or abs(h)>.43:takeover=True
                    if match["gap"]<.26 and abs(h)<.15:takeover=False
                    teacher=[.3,max(-.3,min(.3,1.4*h))]
                    if takeover:control=teacher
                if not all(math.isfinite(q) for q in control):raise ValueError()
            with (outdir/"trace.jsonl").open("a") as f:
                print(json.dumps(dict(t=t_now,frame=frame.name,x=float(pos[0]),y=float(pos[1]),yaw=a,match=match,cmd=[v_app,w_app],pred=pred,teacher=teacher,takeover=takeover,contacts=contact_count,status=status)),file=f)
            if status!="timeout":break
''' +s[s.index('            counts["img"] += 1',s.index('            dx,dy=goal')):]
assert s.count('seq.integrate(')==1
Path('scripts/seq_probe.py').write_text(s)
