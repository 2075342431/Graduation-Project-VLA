import json,base64
from pathlib import Path
root=Path.home()/'桌面/nav-vla'
import sys
adapted='--adapted' in sys.argv
p=root/('回放/OmniVLA微调对照' if adapted else '回放/OmniVLA视觉记忆对照')
data=[]
for folder in [root/('回放/OmniVLA视觉记忆对照' if adapted else '回放/OmniVLA无图四行任务'),p]:
 rows=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
 for r in rows:
    for k in ['frame','target']:
        if r.get(k):r[k]='data:image/jpeg;base64,'+base64.b64encode((folder/r[k]).read_bytes()).decode() if k=='frame' or adapted else r[k]
    if r['pred'].get('received'):assert r['pred']['received']==r['instruction']
 print(len(rows),rows[-1]['status'],sum(bool(r['pending']) for r in rows if 'pending' in r),sum(bool(r['pred']) for r in rows))
 data.append(rows)
h="""<!doctype html><meta charset=utf-8><title>出库与四行巡检 · 视觉记忆对照</title>
<style>body{max-width:1200px;margin:2% auto;padding:14px;background:#f4f6f3;color:#183d38;font:16px/1.55 system-ui}main{display:grid;grid-template-columns:1fr 1fr;gap:20px}article{background:white;padding:15px;border-radius:15px;min-width:0}img,canvas{width:100%;border-radius:9px}button{padding:7px 13px;margin:3px}input{width:60%}small{overflow-wrap:anywhere}strong{color:#a14919}section{position:sticky;top:0;background:#f4f6f3;padding:9px 0}aside{display:grid;grid-template-columns:1fr 1fr;gap:10px}b{color:#126953}@media(max-width:750px){main{display:block}}</style>
<a href="../../项目报告索引.html">项目索引</a><h1>车库 → 巡检 1 至 4 行 → 北侧谷仓</h1>
V8 A · 同一起点与冻结权重 · 无拓扑选路及参考路径 · 仿真坐标仅供复盘
<section><button id=btn>播放</button><input type=range min=0 value=0 id=bar><b id=clock></b></section>
<main></main><h3>两组实走轨迹 · 北向上，格距 5 m</h3><canvas id=overview width=1150 height=330></canvas><h3>上层事件 · 点击跳转至实际生效时刻</h3><div id=log></div>
<p>左侧使用语言，右侧同时改变了视觉记忆、避障提示、异步调用和轨迹融合，无法单独归因于记忆。右侧在已有地标图和专家采集图中按阶段筛选，再由 DeepSeek 核验选图。两次模型前向各预测 8 个点，等权平均，跟踪第 5 点。橙色横线是事后核对用的车库出口线。时间按仿真秒同步，结束的回合停在末帧。</p>
<script>const D="""+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+""";
const panels=D.map((a,i)=>{let el=document.createElement('article');document.querySelector('main').append(el);el.innerHTML='<h2>'+(i?'B　语言 + 目标图双分支':'A　仅语言')+'</h2><b></b><img><div></div><strong></strong><p></p><aside><canvas width=300 height=360></canvas><span><img><small></small></span></aside><small></small>';let z=a.at(-1);el.querySelector('b').textContent=z.t+' s · '+({lidar_guard:'雷达护停',contact:'接触保护',stop_requested:'上层停车',timeout:'超时',cloud_error:'接口异常'})[z.status]+' · 接触 '+z.contacts+' · '+a.filter(r=>r.event?.request_id).length+' 次云端回复';
a.forEach((r,j)=>{if(!r.event)return;let b=document.createElement('button');b.textContent='AB'[i]+' '+r.t+' s '+(r.event.selected||'');b.onclick=()=>{bar.value=j;show()};log.append(b)});return el});
bar.max=Math.max(...D.map(a=>a.length))-1;
function show(){clock.textContent=(+bar.value+1)/2+' 秒';D.forEach((a,i)=>{let j=Math.min(+bar.value,a.length-1),r=a[j],e=a.slice(0,j+1).findLast(q=>q.event)?.event,el=panels[i],q=s=>el.querySelector(s);q('img').src=r.frame;q('div').textContent=r.t+' s · '+r.stage+(r.pending?' · 上层核验中':'')+' · 航向 '+(r.yaw*180/Math.PI).toFixed(1)+'°';q('strong').textContent=r.instruction;q('p').textContent=e?.answer?.reason||'';let target=q('span img');target.hidden=!r.target;if(r.target)target.src=r.target;q('span small').textContent=(e?.selected||'')+' '+(e?.request_id?'请求 '+(e.requested||a.slice(0,j+1).findLast(q=>q.event).t)+' s · ID '+e.request_id:'');q('article > small').innerHTML='<b>绿色 实走</b>　<span style="color:#9043ab">紫色 语言</span>　'+(i?'<span style="color:#097ccb">蓝色 目标图</span>　橙色 融合':'')+'　预测放大 4 倍'+(r.pred.language?'<br>第 5 点方向角（正左负右） '+['language','image','wp'].map(k=>(Math.atan2(r.pred[k][4][1],r.pred[k][4][0])*180/Math.PI).toFixed(2)+'°').join(' / '):'');
let c=q('canvas').getContext('2d'),X=x=>150+(x-r.x)*25,Y=y=>220-(y-r.y)*25;c.fillStyle='#f6f8f6';c.fillRect(0,0,300,360);c.fillStyle='#ddd';for(let k=-40;k<=40;k++){c.fillRect(X(k),0,1,360);c.fillRect(0,Y(k),300,1)}c.fillStyle='#df8949';c.fillRect(0,Y(-21.35),300,2);function line(ps,color){c.beginPath();c.strokeStyle=color;c.lineWidth=3;for(let [x,y] of ps)c.lineTo(x,y);c.stroke()}line(a.slice(0,j+1).map(q=>[X(q.x),Y(q.y)]),'#126953');let u=Math.cos(r.yaw),v=Math.sin(r.yaw);for(let k of ['language','image','wp'])if(r.pred[k])line([[150,220],...r.pred[k].map(([x,y])=>[150+10*(u*x-v*y),220-10*(v*x+u*y)])],k=='image'?'#097ccb':i&&k=='wp'?'#e28117':'#9043ab');c.fillStyle='#126953';c.fillRect(146,216,8,8)})}
let ctx=overview.getContext('2d'),all=D.flat(),xmin=Math.min(...all.map(r=>r.x)),ymin=Math.min(...all.map(r=>r.y)),scale=Math.min(1040/(Math.max(...all.map(r=>r.x))-xmin),240/(Math.max(...all.map(r=>r.y))-ymin)),X=x=>60+(x-xmin)*scale,Y=y=>285-(y-ymin)*scale;
ctx.fillStyle='white';ctx.fillRect(0,0,1150,330);ctx.fillStyle='#ddd';for(let x=-100;x<150;x+=5){ctx.fillRect(X(x),0,1,330);ctx.fillRect(0,Y(x),1150,1)}
D.forEach((a,i)=>{ctx.strokeStyle=ctx.fillStyle=i?'#126953':'#b05c39';ctx.lineWidth=4;ctx.beginPath();for(let r of a)ctx.lineTo(X(r.x),Y(r.y));ctx.stroke();ctx.font='16px sans-serif';ctx.fillText(i?'B':'A',X(a.at(-1).x)+10,Y(a.at(-1).y))});
bar.oninput=show;let timer;btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='播放';return}if(bar.value===bar.max)bar.value=0;btn.textContent='暂停';timer=setInterval(()=>{bar.stepUp();show();if(bar.value===bar.max)btn.click()},200)};show()</script>"""
if adapted:
 h=h.replace("B　语言 + 目标图双分支","B　LoRA + 进度核验").replace("A　仅语言","A　原版 + 旧记忆核验").replace("同一起点与冻结权重","同一起点与四行任务").replace("左侧使用语言，右侧同时改变了视觉记忆、避障提示、异步调用和轨迹融合，无法单独归因于记忆。右侧","两组均为语言与目标图双分支。右侧同时更新 LoRA 和上层逻辑，不能单独归因于权重。右侧").replace("e?.answer?.reason||''","(e?.gate||'')+' '+(e?.answer?.reason||'')").replace('<h1>','　<a href="training.html">训练曲线</a>　<a href="../../架构报告/最新流程与代码架构.html">最新架构</a><h1>')
if adapted:
 h=h.replace('<section>', '<p>两组均完成 0/4 行。距 1 号行南入口最近距离为 A 组 14.85 m、B 组 9.62 m。B 组第 16 次核验仍处于接近阶段，本地进度检查终止。上层原始指令仍为继续，停车后未执行。时间轴超过 94.5 秒后右侧保持末帧。</p><section>',1).replace("stop_requested:'上层停车'","stop_requested:'进度核验停车'").replace("Math.max(...all.map(r=>r.y))","Math.max(-6.5,...all.map(r=>r.y))").replace("D.forEach((a,i)=>{ctx.strokeStyle","ctx.fillStyle='#111';ctx.fillRect(X(-9.25)-4,Y(-6.5)-4,8,8);ctx.fillText('1号行入口',X(-9.25)+8,Y(-6.5));D.forEach((a,i)=>{ctx.strokeStyle")
(p/'index.html').write_text(h)
