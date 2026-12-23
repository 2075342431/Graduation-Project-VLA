"""Prepare an opt-in capture entry from the deployed V8 bridge."""
from pathlib import Path
root=Path(__file__).resolve().parents[2]
s=(root/'step2_ros2_bridge.py').read_text()
def before(marker, line):
    global s
    if s.count(marker)!=1: raise RuntimeError(marker)
    s=s.replace(marker,line+'\n'+marker)
before('args_cli = parser.parse_args()', '''parser.add_argument("--v2-out",required=True)
parser.add_argument("--v2-demo",action="store_true")
import sys
sys.argv.extend(["--four-cameras","--lidar-3d"])''')
before('    while simulation_app.is_running():','''    from research.v2.recorder import Capture
    capture=Capture(args_cli.v2_out,sim_dt)
    if args_cli.v2_demo:
        from research.v2.decisions import Runner
        import json as decision_json
        def scripted(state):
            t=state["history"][-1]["step"]*sim_dt
            return [[.18 if 3<=t+j*.25<7 else 0.,0.] for j in range(4)]
        def emit(record):
            record.update(source="scripted",trainable=False,action_dt=.25)
            with (capture.root/"online.jsonl").open("a") as file:
                print(decision_json.dumps(record,ensure_ascii=False),file=file)
        runner=Runner(scripted,round(.25/sim_dt),"等待后直行四秒，再停车",emit)''')
before('            reset_req["flag"] = False','            raise RuntimeError("start a new V2 episode before reset")')
before('        v_app += max(-0.015, min(0.015, v - v_app))','''        if args_cli.v2_demo:
            v,w=runner.command(sim_step,"contact" if contact_count else None)''')
before('            cloud = PointCloud2()','            capture.lidar(sim_step,points)')
before('        scan_due = sim_step % R.SCAN_DIV == 0','        capture.step(sim_step,v,w,v_app,w_app,pose,contact_count)')
before('            counts["img"] += 1','''            capture.frame(sim_step,rgb,depth,surround)
            if args_cli.v2_demo:
                runner.observe(dict(step=sim_step,lidar=capture.cloud))''')
before('    node.destroy_node()', '    if args_cli.v2_demo: runner.finish(sim_step,"episode_end")')
(root/'v2_capture_bridge.py').write_text(s)
