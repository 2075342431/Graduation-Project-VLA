import json, math, statistics
from pathlib import Path
p=Path.home()/'桌面/nav-vla/回放/OmniVLA原版零样本'
a=[json.loads(s) for s in (p/'trace.jsonl').read_text().splitlines()]
z=a[-1]
times=[r['pred']['seconds'] for r in a if r['pred']]
status=dict(held='通过停稳验收',pose_error='停车位姿未通过',timeout='超时',contact='发生接触',lateral_guard='横向越界保护',lidar_guard='雷达保护')[z['status']]
summary=f"{status}　末帧距目标 {z['dist']:.2f} m　航向误差 {abs(math.degrees(z['rel'][2])):.1f}°　接触计数 {z['contacts']}　{len(times)} 次推理，中位耗时 {statistics.median(times)*1000:.0f} ms"
print(summary)
(p/'index.html').write_text(f"""<!doctype html><meta charset=utf-8><title>OmniVLA 原版零样本试跑</title>
<style>body{{font:17px/1.7 system-ui;background:#f5f7f3;color:#153939;margin:3% auto;width:94%;max-width:1080px}}main{{display:grid;grid-template-columns:2fr 1fr;gap:2em}}img,canvas{{width:100%;border-radius:10px}}button{{padding:9px 18px}}input{{width:75%}}b{{color:#126854}}</style>
<a href="../../项目报告索引.html">返回项目索引</a><h1>OmniVLA 原版 · V8 A 第 3 行</h1>
<b>{summary}</b><main><div><h3>前视相机 · 固定目标 4 m</h3><img id=im><br><button id=btn>播放</button> <input id=bar type=range min=0 value=0 max={len(a)-1}><p id=info></p>
绿色为实走，紫色为模型路点，橙色为跟踪点，蓝圈为目标停车区。示意图每格 1 m。
<p>原版 120000 步权重，未微调。初始横偏 +0.26 m，航向偏差 +8°。输入为前视图和由仿真位姿算出的相对目标。雷达只用于保护。未测语言理解、四视角融合或整场巡检。</p>
<p>本地跟踪第 5 个路点。距目标 0.27 m 内触发制动，连续 3 帧低速后检查距离 ≤0.37 m、航向偏差 ≤15°。单回合仅验证接入。首次调试坐标轴转换有误，已剔除。</p></div>
<canvas id=map width=360 height=720></canvas></main><script>const rows={json.dumps(a)};
""" + """
const c=map.getContext('2d'),X=x=>180+x*90,Y=y=>650-y*90;
function line(points,color,width){c.strokeStyle=color;c.lineWidth=width;c.beginPath();for(let [x,y] of points)c.lineTo(X(x),Y(y));c.stroke()}
function dot(x,y,r,color){c.fillStyle=color;c.beginPath();c.arc(X(x),Y(y),r,0,7);c.fill()}
function show(){let i=+bar.value,r=rows[i];im.src=r.frame; info.textContent=r.t.toFixed(1)+' s　距目标 '+r.dist.toFixed(2)+' m　横偏 '+r.x.toFixed(2)+' m　航向 '+(r.yaw*180/Math.PI).toFixed(1)+'°';
c.fillStyle='white';c.fillRect(0,0,360,720);for(let k=-2;k<=8;k++){line([[k,-1],[k,8]],'#ddd',1);line([[-2,k],[2,k]],'#ddd',1)}
dot(0,4,33,'#cae6ff');dot(0,4,5,'#2463ae');line(rows.slice(0,i+1).map(q=>[q.x,q.y]),'#126854',4);dot(r.x,r.y,6,'#126854');
let a=Math.cos(r.yaw),b=Math.sin(r.yaw),p=(r.pred.wp||[]).map(([x,y])=>[r.x+.1*(a*x-b*y),r.y+.1*(b*x+a*y)]);line([[r.x,r.y],...p],'#7950ba',2);p.forEach(([x,y],j)=>dot(x,y,j===4?6:3,j===4?'#ee7b20':'#7950ba'))}
let timer;bar.oninput=show;btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='播放';return}if(bar.value===bar.max)bar.value=0;btn.textContent='暂停';timer=setInterval(()=>{bar.stepUp();show();if(bar.value===bar.max)btn.click()},250)};show()</script>""")
