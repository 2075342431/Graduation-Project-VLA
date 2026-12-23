import json,csv,sys,html
from pathlib import Path
root=Path('/home/kk/桌面/nav-vla')
out=root/'架构报告/P2外观寻址'
out.mkdir(exist_ok=True)
source=json.load(open('payload.json'))
cases=source['cases']
cases['green']['label']='原句直传 · 出库护停'; cases['skill']['label']='训练提示 · 同权重重试'
cases['retry']['label']='经验改道 · 再次出发'
rows=[]; events={}
for k,c in cases.items():
 x=c['score']; ev=x['correction_events'];slow=x.get('slow_decisions',[])
 types=[e['type'] for e in ev]
 assert x['checkpoint']['sha256'].startswith("1cf347a60566")
 calls=[e for e in ev if e['type']=='cloud_response' and e['result'].get('status')=='advice']
 r=[k,c['label'],x['status'],round(x['active_sim_s'],2),sum(int(a['covered']) for a in x['coverage'].values()),round(x['final_distance_m']*100,2),round(x['final_heading_error_deg'],2),round(x['stop_hold_s'],2),int(x['obstacle_contact']),types.count('verify_stopped'),types.count('upper_layer_rejoin'),types.count('memory_goal_applied'),types.count('geometry_goal_applied'),sum(i['kind']=='request' for i in slow),sum(i['kind']=='decision' for i in slow),sum(i.get('applied',False) for i in slow),types.count('cloud_request'),len(calls),x.get('transit_route','via3')]
 rows.append(r)
 events[k]={'slow':slow,'events':[{a:b for a,b in e.items() if not a.endswith('_jpeg')} for e in ev]}
 print(*r)
headers='编号 条件 结果 仿真秒 覆盖 终点厘米 航向度 停稳秒 接触 确认停车 回接 记忆修正 几何修正 任务请求 有效决策 通过校验 双图请求 双图返回 转场'.split()
with (out/'逐例.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(headers);w.writerows(rows)
(out/'决策事件.json').write_text(json.dumps(events,indent=2,ensure_ascii=False))
table='<div class="table-scroll"><table><thead><tr><th>起点与开关</th><th>终态</th><th>仿真秒</th><th>位置 cm / 航向 °</th><th>回接 / 护停</th><th>记忆 / 几何</th><th>决策通过 / 请求</th><th>双图返回 / 请求</th></tr></thead><tbody>'
for r in rows:
 result={'wrong_row1_entry':'首行入口超差','succeeded':'停稳','corridor_guard':'走廊保护','stalled':'无进展','contact_guard':'接触保护','policy_safety_stop':'策略保护'}.get(r[2],r[2])
 table+=f'<tr><td><a href="#run={r[0]}">{r[1]}</a></td><td>{result}</td><td>{r[3]}</td><td>{r[5]} / {r[6]}</td><td>{r[10]} / {r[9]}</td><td>{r[11]} / {r[12]}</td><td>{r[15]} / {r[13]}</td><td>{r[17]} / {r[16]}</td></tr>'
table+='</tbody></table></div>'
base=(root/'回放/V8两行巡检·记忆与DeepSeek四组对照.html').read_text()
head,js=base.split('id="payload">',1)
js=js.split('</script>',1)[1]
head=head[:head.index('<h1>')].replace('记忆与 DeepSeek 四组对照','真实慢系统与转场对照')+'''<h1>P2 · 去绿色墙壁蓝顶房子旁边停下来</h1>
<p><a href="../架构报告/P2外观寻址/index.html">查看历史图像、目标核验和选路依据</a> · 车库出发，借道通行，无巡检要求。</p>
<p><a href="../架构报告/P2外观寻址/逐例.csv">完整指标 CSV</a>　<a href="../架构报告/P2外观寻址/决策事件.json">逐次决策记录</a></p>'''+table+head[head.index('<nav id="trials"'):]
head=head.replace('<h2>记忆纠偏与 DeepSeek 核验</h2>','<h2>慢系统 · 事件与下一步</h2><div id="decision"></div><h2>记忆纠偏与 DeepSeek 核验</h2>')
js=js.replace('  showReviews();','''  showReviews();
  const cell=$("#decision");cell.replaceChildren();
  const stream=score.slow_decisions||[];
  if(!stream.length)cell.textContent="该组关闭任务模型。";
  for(const q of stream.filter(z=>z.kind==="request")){
    const d=stream.find(z=>z.kind!=="request"&&z.sequence===q.sequence);
    const line=document.createElement("p");
    line.append(button(q.t.toFixed(1)+" s · "+q.packet.trigger,q.t));
    const candidates=q.packet.candidates.map(c=>c.route_id+" 净空 "+c.clearance_m.toFixed(2)+" m").join(" / ");
    line.append(document.createTextNode(" "+candidates+" · "+(d?.advice?d.advice.route_id+" "+d.advice.skill+" · "+d.advice.reason:"本地回退 "+(d?.error||"无返回"))));
    if(d)line.append(button(d.t.toFixed(1)+" s "+(d.applied?"通过校验":"未采用"),d.t));
    cell.append(line);
  }''').replace('const types={memory_goal_applied','const types={geometry_goal_applied:"几何短前视",route_blocked:"地图封堵 3 号通道",route_selected:"选路 "+score.transit_route,route_reopened:"解除封堵",skill_handoff:"阶段交接",memory_goal_applied').replace('e.type==="memory_goal_applied") {','e.type==="memory_goal_applied" || e.type==="geometry_goal_applied") {').replace('valid?id:"A_cloud"','valid?id:Object.keys(cases)[0]')
assert 'id="decision"' in head
target=root/'回放/P2外观寻址·绿墙蓝顶房子.html'
js=js.replace('if(name==="row_3_transit")','if(name==="row_4_transit")return "借 4 号通道北上";if(name==="dock_packing")return "东南分拣仓停靠";if(name==="south_to_packing")return "南侧转场";if(name==="row_3_transit")')
js=js.replace("出库直进 1 号行","车库出发").replace("dock_target","目标旁停稳").replace('"果行覆盖",score.turn_only?"专项":count+"/"+Object.keys(score.coverage).length','"任务","到点停靠"')
js=js.replace("出库直进 1 号行","出库进入指定首行").replace("const statuses={","const statuses={wrong_row1_entry: '首行入口超差',").replace("cell.replaceChildren();","cell.replaceChildren();cell.textContent=score.user_instruction;")
target.write_text(head+'id="payload">'+json.dumps(source,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')+'</script>'+js)
