from pathlib import Path
root=Path(__file__).resolve().parents[2]
s=(root/'step2_ros2_bridge.py').read_text()
def before(key,value):
    global s
    assert s.count(key)==1,key
    s=s.replace(key,value+'\n'+key)
before('args_cli = parser.parse_args()', 'parser.add_argument("--out21",required=True)')
before('    while simulation_app.is_running():','''    from research.v2.batch21 import Batch
    assert contact_view is not None and surround
    batch=Batch(args_cli.out21,agri,sim_dt)''')
before('        if reset_req["flag"]:', '''        if reset_req["flag"]: raise RuntimeError("external reset")
        if batch.done:
            if not batch.begin(sim_step,contact_count):break
            reset_req.update(flag=True,pose=batch.task["spawn"])''')
before('        v_app += max(-0.015, min(0.015, v - v_app))','        v,w=batch.control(sim_step,pose if sim_step else None)')
before('            cloud = PointCloud2()','            batch.capture.lidar(sim_step-batch.base,points)')
before('        scan_due = sim_step % R.SCAN_DIV == 0','        batch.record(sim_step,v,w,v_app,w_app,pose,contact_count,lv,av)')
s=s.replace('camera_due = sim_step % camera_div == 0','camera_due = (sim_step-batch.base) % camera_div == 0')
before('            counts["img"] += 1','''            batch.capture.frame(sim_step-batch.base,rgb,depth,surround)
            batch.frame_count+=1''')
before('        if t_sim - last_report >= 1.0:', '        if batch.done: batch.finish(sim_step-batch.base)')
(root/'v21_bridge.py').write_text(s)
