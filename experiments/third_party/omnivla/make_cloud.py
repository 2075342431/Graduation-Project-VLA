from pathlib import Path
s=Path('scripts/seq_probe.py').read_text()
s=s[:s.index('    from sequence import')] + '''    import os
    from reloc import Reloc as Field,root
    variant=os.environ['WEIGHT']
    dagger=variant in ('coach','assisted','verified','renew','origin','renewcloud')
    order=os.environ.get('TESTS','southbound northTurn southTurn unseen').split()
    parent=outdir
    change=True
    assert contact_view is not None
    while simulation_app.is_running():
        if change:
            if not order:break
            case=order.pop(0)
            seq=Field(case)
            outdir=parent/case
            outdir.mkdir()
            reset_req.update(flag=True,pose=seq.spawn)
            (outdir/'start.json').write_text(json.dumps(dict(case=case,variant=variant,spawn=seq.spawn,end=seq.end)))
            change=False
            control=(0.,0.)
            takeover=stopping=contact_active=False
            hold=contact_count=0
            status='running'
            begin=sim_step
            budget=dict(southbound=40,northTurn=80,southTurn=80,unseen=94,mission=860)[case]
            if case=='mission':
                from mission_review import Review
                review=Review(outdir)
''' + s[s.index('        t_sim = sim_step * sim_dt'):]
s=s.replace('            match=seq.query(frame)','''            local_t=(sim_step-begin)*sim_dt
            match=seq.query(frame)
            event=None''')
s=s.replace('            if stopping and math.hypot','''            if status=='running' and local_t>=budget:status='timeout'
            if status=='running' and case=='mission' and os.getenv('DEEPSEEK_API_KEY') and local_t>=1.5:
                event=review.check(match,frame,local_t,stopping)
                if event and event['halt']:status='review_hold'
            if stopping and status=='running' and math.hypot''')
s=s.replace('t_now>=1.5 and status=="timeout"','local_t>=1.5 and status=="running"')
s=s.replace('dict(t=t_now,frame=frame.name','dict(t=round(local_t,3),event=event,frame=frame.name')
s=s.replace('if status!="timeout":break','''if status!="running":
                print("RESULT",case,status,local_t,flush=True)
                change=True''')
s=s.replace('match["at_end"] and match["gap"]<.45','match["at_end"]')
s=s.replace('if match["gap"]>.4 or abs(h)>.43','if match["gap"]>.32 or abs(h)>.32')
s=s.replace('if match["gap"]<.26 and abs(h)<.15','if match["gap"]<.18 and abs(h)<.10')
s=s.replace('            match=seq.query(frame)',"""            if variant in ('assisted','verified'):
                seq.x,seq.y,seq.yaw=float(pos[0]),float(pos[1]),a
            match=seq.query(frame)""")
s=s.replace('            match=seq.query(frame)','            seq.yaw=a;match=seq.query(frame)')
Path('scripts/field_probe.py').write_text(s)
