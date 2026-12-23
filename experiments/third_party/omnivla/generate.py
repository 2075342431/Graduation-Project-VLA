from pathlib import Path
s=Path('scripts/step2_ros2_bridge.py').read_text()
def before(marker,code):
    global s
    assert s.count(marker)==1
    s=s.replace(marker,code+'\n'+marker)
before('args_cli = parser.parse_args()', 'parser.add_argument("--omni-out",required=True)')
before('    while simulation_app.is_running():','''    import socket
    from PIL import Image as PILImage
    outdir=Path(args_cli.omni_out)
    control=(0.,0.)
    goal=(0.,4.,math.pi/2)
    reset_req.update(flag=True,pose=(.26,0.,math.pi/2+.14))
    stopping=False
    hold=0
    status="timeout"
    assert contact_view is not None''')
before('        v_app += max(-0.015, min(0.015, v - v_app))','''        v,w=control
        if stopping or contact_count:
            v,w=0.,0.''')
before('            counts["img"] += 1','''            frame=outdir/f"{sim_step}.jpg"
            PILImage.fromarray(rgb).save(frame,quality=94)
            a=math.atan2(rot[1,0],rot[0,0])
            dx,dy=goal[0]-float(pos[0]),goal[1]-float(pos[1])
            rel=[dx*math.cos(a)+dy*math.sin(a),dy*math.cos(a)-dx*math.sin(a),math.remainder(goal[2]-a,math.tau)]
            distance=math.hypot(dx,dy)
            pred={}
            if contact_count:status="contact"
            elif abs(pos[0])>.78:status="lateral_guard"
            elif scan is None or not np.isfinite(scan).any() or np.nanmin(scan)<.52:status="lidar_guard"
            elif distance<=.27:stopping=True
            if stopping and math.hypot(*lv[:2])<.055 and abs(av[2])<.1:
                hold+=1
                if hold>=3:status="held" if distance<=.37 and abs(rel[2])<=math.radians(15) else "pose_error"
            else:hold=0
            if not stopping and t_now>=1.5 and status=="timeout":
                with socket.socket(socket.AF_UNIX) as pipe:
                    pipe.settimeout(20)
                    pipe.connect("/workspace/nav-platform/data/omnivla/infer.sock")
                    pipe.sendall(json.dumps(dict(frame=str(frame),goal=rel)).encode()+b"\\n")
                    pred=json.loads(pipe.makefile("rb").readline())
                control=(pred["v"],pred["w"])
                if not all(math.isfinite(q) for q in control):raise ValueError()
            with (outdir/"trace.jsonl").open("a") as f:
                print(json.dumps(dict(t=t_now,frame=frame.name,x=float(pos[0]),y=float(pos[1]),yaw=a,dist=distance,rel=rel,cmd=[v_app,w_app],pred=pred,contacts=contact_count,status=status)),file=f)
            if status!="timeout":break''')
Path('scripts/omni_probe.py').write_text(s)
