from pathlib import Path
import json
p=Path.home()/'桌面/nav-vla/回放/OmniVLA无图四行任务'
rows=[json.loads(s) for s in (p/'trace.jsonl').read_text().splitlines()]
assert all((p/r['frame']).exists() for r in rows)
z=rows[-1]
print(len(rows),z['status'],z['stage'],sum(bool(r['pred']) for r in rows))
h="""<!doctype html><meta charset=utf-8><title>无拓扑图 · 四行巡检</title>
<style>body{max-width:1100px;margin:3% auto;background:#f4f6f3;color:#183d38;font:16px/1.6 system-ui}main{display:grid;grid-template-columns:60% 38%;gap:2%}canvas,img{width:100%;border-radius:12px}input{width:80%}button,select{padding:8px;max-width:100%}article{background:white;padding:14px;border-radius:12px}strong{color:#995021}</style>
<a href="../../项目报告索引.html">返回项目索引</a><h1>车库 → 1、2、3、4 行 → 北侧谷仓</h1>
<p>V8 A · 冻结 OmniVLA · 仅前视画面与语言 · 无拓扑图、无参考路径、无相对目标</p>
<h3 id=result></h3>
<p>本次独立验收 · 13.5 s 车体中心越过出口线，之后上层仍然要求直行。34.5 s 雷达保护终止，未进入第 1 行，完成 0/4。出口线仅供事后核对。</p><main><section><img id=photo><button id=btn>播放</button> <input type=range id=bar min=0 value=0><p id=info></p>
<article><b>DeepSeek 阶段判断　</b><select id=events></select><p id=reason></p><strong id=instruction></strong><p id=req></p></article>
<p>模型判断需和实走核对。仿真位姿仅供记录。雷达和接触只触发保护，本地跟踪第 5 个预测点。每次上层请求使用当前与至多两张历史前视图。</p></section>
<section><canvas id=plot width=430 height=560></canvas><p>局部俯视图，北向上。绿线为实走轨迹，紫点为当前模型预测，橙点为跟踪目标。灰色网格间隔 1 m。</p></section></main><script>const rows="""+json.dumps(rows).replace('<','\\u003c')+""";
let z=rows.at(-1),calls=rows.filter(r=>r.event?.request_id);
result.textContent=({contact:'接触保护停车',lidar_guard:'雷达保护停车',timeout:'达到时间上限',cloud_error:'云端请求异常',stop_requested:'上层请求停车'})[z.status]+' · '+z.t+' s · 上层阶段 '+z.stage+' · 云端有效回复 '+calls.length+' 次 · OmniVLA 推理 '+rows.filter(r=>r.pred.wp).length+' 次';
bar.max=rows.length-1;events.add(new Option('等待决策',0));rows.forEach((r,i)=>{if(r.event)events.add(new Option(r.t+' s · '+r.stage,i))});
events.onchange=()=>{bar.value=events.value;show()};let c=plot.getContext('2d');
function show(){let i=+bar.value,r=rows[i],j=rows.slice(0,i+1).findLastIndex(q=>q.event),e=rows[j]?.event;events.value=Math.max(0,j);photo.src=r.frame;info.textContent=r.t+' s　坐标 '+r.x.toFixed(2)+', '+r.y.toFixed(2)+' m　接触 '+r.contacts;reason.textContent=e?.answer?.reason||e?.error||'';instruction.textContent=r.instruction;req.textContent=e?.request_id||'';
let X=x=>215+(x-r.x)*42,Y=y=>300-(y-r.y)*42;c.fillStyle='white';c.fillRect(0,0,430,560);c.fillStyle='#eee';for(let k=-40;k<=40;k++){c.fillRect(X(k),0,1,560);c.fillRect(0,Y(k),430,1)}
c.fillStyle='#bd6335';c.fillRect(0,Y(-21.35),430,2);c.fillText('EXIT',10,Y(-21.35)-5);c.strokeStyle='#176954';c.lineWidth=4;c.beginPath();for(let q of rows.slice(0,i+1))c.lineTo(X(q.x),Y(q.y));c.stroke();function dot(x,y,color,s){c.fillStyle=color;c.beginPath();c.arc(x,y,s,0,7);c.fill()}dot(215,300,'#176954',6);let a=Math.cos(r.yaw),b=Math.sin(r.yaw);(r.pred.wp||[]).forEach(([x,y],k)=>dot(215+4.2*(a*x-b*y),300-4.2*(b*x+a*y),k==4?'orange':'purple',k==4?5:2))}
let timer;btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='播放';return}if(bar.value==bar.max)bar.value=0;btn.textContent='暂停';timer=setInterval(()=>{bar.stepUp();show();if(bar.value==bar.max)btn.click()},200)};bar.oninput=show;show()</script>"""
(p/'index.html').write_text(h)
