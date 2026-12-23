"""Publish Astra continuation segments alongside the frozen V3 comparison."""
import json
import math
from pathlib import Path

from report_helpers import dump, table
from v3_display import coverage_of, dist, outcomes, page

root = Path.home()/'桌面/nav-vla/v3.0'
archive = root/'回放'
dest = root/'断点续跑'
bank = json.loads((archive/'field/index.json').read_text())
rows = []
resumes = []
metrics = []
checks = []
length = 0
wall = 0
segments = [archive, dest, *sorted(dest.glob('续段-*'))]
for n, folder in enumerate(segments):
    if (archive/'frozen.sha256').read_bytes() != (folder/'frozen.sha256').read_bytes():
        raise ValueError('frozen data mismatch')
    path = folder/'pure_vlm'
    start = json.loads((path/'start.json').read_text())
    batch = list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
    if start['mode']!='pure_vlm' or start.get('offset',0)!=len(rows)*.5:
        raise ValueError('invalid segment')
    if n:
        stop = rows[-1]
        if stop['status']!='api_failure' or stop['match']['odom']!=start['odom']:
            raise ValueError('invalid resume source')
        first = batch[2]
        delta = math.degrees(abs(math.remainder(first['yaw']-stop['yaw'],math.tau)))
        checks.append([stop['t'],first['t'],f"{100*dist(first,stop):.2f}",f"{delta:.3f}",
                       f"{stop['match']['match']} → {first['match']['match']}",
                       f"{stop['match']['goal']} → {first['match']['goal']}"])
        resumes.append(dict(stop=len(rows)-1,restart=len(rows)+2))
        batch[0]['reset'] = True
    for r in batch:
        if r['t']!=(len(rows)+1)*.5 or r['teacher'] or r['takeover']:
            raise ValueError('invalid frame or takeover')
        if len(r['views'])!=4 or not all((path/f).is_file() for f in r['views']):
            raise ValueError('incomplete surround frames')
        if n:
            r['resumed'] = True
        prefix = '../回放/' if not n else '' if n==1 else folder.name+'/'
        r['views'] = [prefix+'pure_vlm/'+f for f in r['views']]
        rows.append(r)
    length += sum(dist(a,b) for a,b in zip(batch,batch[1:]))
    wall += batch[-1]['wall']
    events = [r['event'] for r in batch if r['event']]
    calls = [a for e in events for a in e['attempts']]
    metrics.append(['中断前' if not n else f'续跑 {n}',batch[-1]['t'],round(batch[-1]['wall']),
                    sum('answer' in e for e in events),len(calls),sum('error' in a for a in calls),
                    sum((a.get('usage') or {}).get('total_tokens',0) for a in calls),
                    ' / '.join(map(str,coverage_of(rows)))])
last = rows[-1]
result = '进行中' if last['status']=='running' else outcomes[last['status']]
distance = dist(last,bank[start['end']])
coverage = coverage_of(rows)
title = 'V3.0　B 组 Astra 断点续跑'
summary = (f"{result}　累计 {last['t']} 秒，四行覆盖 {sum(coverage)}/96 段，"
           f"行驶 {length:.1f} 米，接触 {sum(s['contacts'] for s in rows if s['status']=='contact')} 次，"
           f"距谷仓停车点 {distance:.2f} 米。")
if last['status']=='held':
    summary += '已触发本地到点制动并连续三帧低速。'
print(summary)
body = f'<aside><b>{summary}</b>　全程由 Astra 生成行驶动作，专家接管关闭。</aside>'
if last['status']=='lost':
    m = last['match']
    ref = bank[m['match']]
    heading = math.degrees(math.remainder(last['yaw']-ref['yaw'],math.tau))
    body += (f"<h2>偏离保护触发记录</h2><p>{last['t']} 秒，里程计与历史匹配点 #{m['match']} "
             f"相距 {m['gap']:.2f} 米，超过 1.80 米。相对历史航向偏差 {heading:+.1f}°（左正右负）。"
             f"最近雷达回波 {last['scan']['最近']:.2f} 米，净空阈值 0.52 米。"
             f"末帧实测车速 {last['measured'][0]:.2f} 米/秒，系统下发零速后结束记录，停稳未核验。</p>")
body += table('阶段 累计仿真秒 本段墙钟秒 有效决策 请求次数 失败请求 已报告Token 累计四行分段',metrics)
body += f'<p>每行按 24 个一米区间去重，方向正确且距行中心小于 1.1 米计入。累计墙钟 {wall:.0f} 秒，含接口等待。跨段重置位移从行驶里程中扣除。</p>'
body += '<h2>断点复核</h2>'+table('中断秒 复核秒 位置差/cm 航向差/° 历史匹配 目标图',checks)
body += """<p>首轮在第 3 行连续两次 HTTP 502。恢复时用末帧位姿重置底盘，车速归零，恢复独立里程计、匹配游标与最近三步反馈，静止采集 1.5 秒后重新请求动作。累计预算 860 秒。</p>
<p>本页展示分段续跑，原三组单次实验单独保留。Astra 使用四相机、雷达净空、历史匹配和目标图。绝对位置用于重置和评分。续跑遇到临时网络异常时，静止等待 15 秒再重试一次。</p>"""
viewer = Path(__file__).with_name('v3_viewer.html').read_text()
viewer = viewer[viewer.index('<nav id="tabs">'):]
viewer = viewer.replace("mode+'/'+v","v").replace('首轮实测','分段记录')
viewer = viewer.replace('绿线为实走，红色为专家接管，蓝点为历史目标，灰线为其余组同期轨迹。','绿线为中断前，紫线为续跑，橙点为中断位置，蓝点为历史目标。')
viewer = viewer.replace('<!--RESULTS-->',body).replace('/*PAYLOAD*/',dump(dict(
    runs=dict(pure_vlm=rows),names={},bank=bank,status=outcomes,resumes=resumes,memoryRoot='../回放/field/')))
links = '<a href="../index.html">V3.0 架构报告</a>　<a href="../回放/index.html">首轮三组对照</a>'
output = page(title,links+'<h1>'+title+'</h1><b>'+summary+'</b>'+viewer)
tmp = dest/'index.html.tmp'
tmp.write_text(output)
tmp.replace(dest/'index.html')
