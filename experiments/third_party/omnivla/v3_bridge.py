"""Build a private Isaac Lab probe from the existing V8 sequence harness."""
from pathlib import Path
import sys


def restore(source, seq, driver):
    import json
    import math

    previous = json.loads((source/'start.json').read_text())
    if previous['mode'] != 'pure_vlm' or driver.mode != 'pure_vlm' or previous['end'] != seq.end:
        raise ValueError('incompatible resume source')
    rows = [json.loads(line) for line in (source/'trace.jsonl').read_text().splitlines()]
    stop = rows[-1]
    if stop['status'] != 'api_failure' or not stop['event']['halt'] or stop['t'] >= 860:
        raise ValueError('expected interrupted Astra decision with remaining budget')
    last_t = previous.get('offset', 0)
    cursor = previous.get('cursor', 0)
    history = list(previous.get('history', []))
    for row in rows:
        if (row['contacts'] or row['takeover'] or row['t'] != last_t + .5
                or (row is not stop and row['status'] != 'running')):
            raise ValueError('unsafe or discontinuous resume trace')
        last_t = row['t']
        match = row['match']
        if match['corrected']:
            cursor = match['anchor']
        cursor = max(match['match'],cursor)
        if row['pred']:
            history.append(dict(t=last_t,intent=row['pred']['intent'],
                                cmd=row['control'],measured=row['measured']))
    spawn = (stop['x'],stop['y'],stop['yaw'])
    odom = stop['match']['odom']
    index = stop['match']['match']
    if not (0 <= index <= cursor <= seq.end and all(map(math.isfinite, (*spawn,*odom)))):
        raise ValueError('invalid resume pose or memory index')
    seq.spawn = spawn
    seq.x,seq.y,seq.yaw = odom
    seq.last = cursor
    driver.stage = max(k for k,(j,_) in enumerate(driver.events) if index >= j)
    driver.history = history[-3:]
    return dict(source=str(source),offset=last_t,odom=odom,cursor=cursor,
                match=index,history=driver.history,stage=driver.events[driver.stage][1])


def build(source):
    prefix, rest = source.split('    from sequence import', 1)
    prefix = prefix.replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))",repr("/workspace/nav-platform"))
    # PhysX completed a ray with no hit. Use the measured lower bound for
    # safety only, retaining infinity for point cloud and ROS messages.
    assert "best[0] < R.SCAN_RANGE else np.inf" in prefix
    loop = rest[rest.index('        t_sim = sim_step * sim_dt'):]
    before, after = loop.split('            match=seq.query(frame)',1)
    tail = after[after.index('            counts["img"] += 1'):]
    if 'surround.publish' not in before or 'seq.integrate' not in before:
        raise ValueError('V8 harness missing surround cameras or odometry')
    if 'pub_scan.publish(ls)' not in before:
        raise ValueError('Cannot locate lidar safety check')
    before = before.replace('pub_scan.publish(ls)', '''pub_scan.publish(ls)
            guard_scan = np.where(np.isposinf(scan), R.SCAN_RANGE, scan)
            if sim_step * sim_dt >= 1.5:
                safety = scan_summary(guard_scan)
                safety_flags = []
                if safety is None:
                    safety_flags.append('invalid_scan')
                elif safety['最近'] < .52:
                    safety_flags.append('lidar_guard')
                if safety_mode == 'full' and safety_flags and not emergency:
                    emergency = safety_flags[0]
                    control = (0., 0.)
                    v_app = w_app = 0.''')
    startup = '''
    import os
    from v3_reloc import Reloc
    from field import mem
    from mission_review import events
    from v3_policy import Driver, scan_summary, MODES
    from v3_service import infer

    mode = os.environ['V3_MODE']
    assert mode in MODES and surround is not None and contact_view is not None
    safety_mode = os.environ.get('V3_SAFETY_MODE', 'full').lower()
    if safety_mode not in ('full', 'observe', 'off'):
        raise ValueError('V3_SAFETY_MODE must be full, observe, or off')
    seq = Reloc('mission')
    bank = [mem / r['frame'] for r in seq.records]
    driver = Driver(mode,bank,events,seq.end,infer)
    from v3_bridge import restore
    source = os.environ.get('V3_RESUME')
    resume = restore(Path(source),seq,driver) if source else {}
    offset = resume.get('offset',0)
    reset_req.update(flag=True,pose=seq.spawn)
    takeover = stopping = False
    emergency = None
    guard_scan = None
    hold = 0
    begin_wall = time.monotonic()
    status = 'running'
    (outdir/'start.json').write_text(json.dumps(dict(mode=mode,safety_mode=safety_mode,
                                                     spawn=seq.spawn,end=seq.end,**resume)))
    while simulation_app.is_running():
'''
    decision = '''
            seq.yaw = a
            views = [frame]
            for side in ('left','right','rear'):
                side_camera = surround.views[side][0]
                data = side_camera.data.output['rgb'].torch[0,:,:,:3].contiguous().cpu().numpy()
                side_frame = outdir / f'{sim_step}_{side}.jpg'
                PILImage.fromarray(data).save(side_frame,quality=83)
                views.append(side_frame)
            t = offset + round(float(t_now),3)
            measured = [float(lv[0]*rot[0,0]+lv[1]*rot[1,0]),float(av[2])]
            safety = scan_summary(guard_scan)
            safety_flags = list(locals().get('safety_flags', []))
            event = teacher = None
            pred = {}
            control = (0.,0.)
            match = {}
            try:
                match = seq.query(frame)
                if contact_count and safety_mode == 'full':
                    status = 'contact'
                elif emergency:
                    status = emergency
                elif t>=860:
                    status = 'timeout'
                elif t_now>=1.5:
                    if safety_mode == 'full' and not safety:
                        status = 'invalid_scan'
                    elif safety_mode == 'full' and safety['最近'] < .52:
                        status = 'lidar_guard'
                    elif safety_mode == 'full' and match['gap']>1.8:
                        status = 'lost'
                    elif safety_mode == 'full' and resume and t == offset+1.5 and (
                            math.hypot(pos[0]-seq.spawn[0],pos[1]-seq.spawn[1]) > .1
                            or abs(math.remainder(a-seq.spawn[2],math.tau)) > .05
                            or abs(match['match']-resume['match']) > 2):
                        status = 'resume_mismatch'
                    else:
                        stopping = stopping or match['at_end']
                        if not stopping or (mode=='assisted' and driver.stage<len(events)-1):
                            control,pred,event = driver.step(t,views,match,safety,measured)
                            if event and event['halt']:
                                status = 'review_hold' if 'answer' in event else 'api_failure'
                        if stopping:
                            control = (0.,0.)
                            hold = hold+1 if math.hypot(*lv[:2])<.055 and abs(av[2])<.1 else 0
                            if hold>=3 and status=='running':
                                status = 'held'
                        elif status=='running' and mode=='assisted':
                            goal = seq.records[match['goal']]
                            h = math.remainder(math.atan2(goal['y']-pos[1],goal['x']-pos[0])-a,math.tau)
                            if match['gap']>.32 or abs(h)>.32:
                                takeover = True
                            elif match['gap']<.18 and abs(h)<.10:
                                takeover = False
                            teacher = [.3,max(-.3,min(.3,1.4*h))]
                            if takeover:
                                control = teacher
                        if not all(math.isfinite(x) and abs(x)<=.30001 for x in control):
                            status = 'invalid_action'
            except Exception as exc:
                status = 'service_error'
                print('V3 service error', type(exc).__name__,flush=True)
            if status!='running':
                control = (0.,0.)
                write_cmd(0.,0.)
            row = dict(t=t,frame=frame.name,views=[x.name for x in views],wall=time.monotonic()-begin_wall,
                       x=float(pos[0]),y=float(pos[1]),yaw=a,match=match,cmd=[float(v_app),float(w_app)],
                       control=control,measured=measured,pred=pred,event=event,scan=safety,teacher=teacher,
                       takeover=takeover and teacher is not None,contacts=int(contact_count),
                       safety_mode=safety_mode,safety_flags=safety_flags,status=status)
            with (outdir/'trace.jsonl').open('a') as stream:
                print(json.dumps(row,ensure_ascii=False),file=stream)
            if status!='running':
                print('RESULT',mode,status,t,flush=True)
                break
'''
    return prefix + startup + before + decision + tail


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    program = build(Path('scripts/seq_probe.py').read_text())
    compile(program, 'v3_isaac.py','exec')
    (folder/'v3_isaac.py').write_text(program)
    launcher = Path('scripts/step2_run.sh').read_text()
    old = '$REPO_ROOT/scripts/step2_ros2_bridge.py'
    assert launcher.count(old)==1
    (folder/'launch.sh').write_text(launcher.replace(old,str(folder/'v3_isaac.py')).replace(
        'REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"','REPO_ROOT=/workspace/nav-platform'))
