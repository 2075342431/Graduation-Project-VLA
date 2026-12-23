from pathlib import Path
import json,html,statistics,math,collections
root=Path.home()/'桌面/nav-vla'
folder='多起点记忆与四行验收'
p=root/'回放'/folder
records=json.loads((p/'field/index.json').read_text())
def read(f):return list(map(json.loads,f.read_text().splitlines())) if f.exists() else []
from report_helpers import style,dump,table
metrics=read(p/'metrics.jsonl')
trained=json.loads((p/'split.json').read_text()) if (p/'split.json').exists() else []
cases={'southbound':'2 行南向沿行','northTurn':'北端 1 → 2','southTurn':'南端 2 → 3','unseen':'偏置出库入行','mission':'四行巡检与谷仓停靠'}
titles={'base':'原版','candidate':'新 LoRA','coach':'在线专家','cloud':'DeepSeek 自主组','assisted':'辅助组 · 双图核验','verified':'辅助组 · 三图核验'}
runs={};stats={};scores=[];labels=[];reviews=[]
reason=dict(lost='记忆偏离保护',held='停稳',contact='接触中断',lidar_guard='雷达护停',invalid_scan='测距无效',review_hold='核验未放行',timeout='超时',running='进行中')
for name in titles:
    for case in cases:
        k=name+'/'+case
        rows=read(p/k/'trace.jsonl')
        if not rows:continue
        runs[k]=rows
        z=rows[-1]
        start=json.loads((p/k/'start.json').read_text())
        goal=records[start['end']]
        dist=lambda r,q:math.hypot(r['x']-q['x'],r['y']-q['y'])
        errors=[dist(r,records[r['match']['match']]) for r in rows]
        angles=[abs(math.degrees(math.remainder(r['yaw']-records[r['match']['match']]['yaw'],math.tau))) for r in rows]
        good=sum(e<=1 and a<=45 for e,a in zip(errors,angles))
        success=z['status']=='held' and dist(z,goal)<=.75 and not z['contacts']
        stats[k]=dict(frames=len(rows),status=z['status'],pass_test=success,goal_error=dist(z,goal),contact=z['contacts'],retrieval=good/len(rows),max_error=max(errors),start=start['spawn'],teacher=sum(r['teacher'] is not None for r in rows),takeovers=sum(r['takeover'] and r['teacher'] is not None for r in rows))
        scores.append([titles[name],cases[case],reason[z['status']],z['t'],round(dist(z,goal),2),f'{good}/{len(rows)}',round(max(errors),2),z['contacts'],stats[k]['takeovers']])
        for r in rows:
            if r['teacher'] is not None:
                labels.append(dict(episode=k,frame=r['frame'],policy=r['pred'],teacher=r['teacher'],takeover=r['takeover'],target=r['match']['target'],contact=r['contacts']))
            if r['event']:reviews.append(dict(r['event'],group=titles[name]))
(p/'audit.json').write_text(dump(stats))
(p/'online.jsonl').write_text(''.join(dump(x)+'\n' for x in labels))
def coverage_for(rows):
    return [len({int(r['y']+6.5) for r in rows if abs(r['x']-x)<1.1 and -6.5<=r['y']<17.5 and math.sin(r['yaw'])*(-1)**i>0}) for i,x in enumerate([-9.25,-5.15,0,5.15])]
patrol=runs.get('cloud/mission',[])
coverage=[]
for i,x in enumerate([-9.25,-5.15,0,5.15]):
    bins={int(r['y']+6.5) for r in patrol if abs(r['x']-x)<1.1 and -6.5<=r['y']<17.5 and math.sin(r['yaw'])*(-1)**i>0}
    coverage.append(len(bins))
overview=table('组别 试验 结果 秒 终点误差/m 检索符合帧 峰值误差/m 接触 接管帧',scores)
if patrol:
    overview+=f'<aside>自主组四行按方向核对的车体经过分段　{coverage} / 每行 24 段。按距行中线小于 1.1 m、航向与任务同向的 1 m 分段计数。仅衡量行驶覆盖。实际结束原因　{reason[patrol[-1]["status"]]}。</aside>'
overview+='<p>检索符合帧为历史匹配位置与仿真实走相差不超过 1 m、航向差不超过 45° 的帧数。峰值误差按同一位置差取最大值。终点误差使用最后真实位置与该试验目标图位置的距离。停稳且误差 ≤0.75 m、无接触才列为短程通过。指标为本轮预览口径。</p>'
if patrol:
    drift=[]
    for t in [25.5,75.5,125.5,146.5,160.5,174.5]:
        r=min(patrol,key=lambda r:abs(r['t']-t))
        x,y,h=r['match']['odom']
        drift.append([t,round(math.hypot(r['x']-x,r['y']-y),2),round(r['match']['gap'],2),round(math.hypot(r['x']-records[r['match']['match']]['x'],r['y']-records[r['match']['match']]['y']),2)])
    overview+='<h3>自主组 · 第一行北端为什么失配</h3>'+table('仿真秒 积分位置误差/m 控制侧估计偏离/m 复盘实测偏离/m',drift)
    overview+='<p>上层在 146.5 秒放行北端转场，之后没有再次介入。位置累计误差使本地低估了偏离程度。最后一次匹配时，控制侧检测到偏离超过 1.8 m，触发终止。还需用相同驾驶策略单独切换定位方式，才能估算定位和动作各自的影响。</p>'
if 'assisted/mission' in runs:
    a=runs['assisted/mission']
    overview+=f'<aside>辅助诊断四行覆盖　{coverage_for(a)} / 每行 24 段。该组每次查询都使用仿真位置与朝向纠正定位，允许专家接管。共 {sum(bool(r["teacher"]) for r in a)} 帧标注，{sum(bool(r["teacher"]) and r["takeover"] for r in a)} 帧接管，结果不可作为独立驾驶或纯视觉定位成绩。</aside>'
if 'verified/mission' in runs:
    a=runs['verified/mission']
    overview+=f'<aside>三图辅助复测　{coverage_for(a)} / 每行 24 段。依旧使用仿真真值校正与专家接管。{sum(bool(r["teacher"]) for r in a)} 帧标注，{sum(bool(r["teacher"]) and r["takeover"] for r in a)} 帧接管。阶段核验分别发送当前实拍、当前位置历史匹配图、未来目标图。</aside>'
retrieval=json.loads((p/'retrieval.json').read_text())
values=[retrieval[key] for key in cases if key in retrieval]
total=[sum(a) for a in zip(*values)]
overview+='<h3>同一批实拍上的离线检索核查</h3>'+table('原版回放 帧数 单帧像素 仅积分位姿 二者全库 当前滑窗 库内存在合格观测 近似最近位置',[[cases[k],*retrieval[k]] for k in cases if k in retrieval]+[['合计',*total]])
overview+='<p>每列按相同的位置与航向标准统计。前三种重检对桌面压缩实拍逐帧全库搜索，不沿用前一帧索引。当前滑窗为原始分辨率实跑日志，含历史与进度限制。近似最近位置表示所选位置与最邻近记忆的距离差 ≤0.25 m，不约束朝向。比较受压缩和窗口差异影响，不能据此推断驾驶成功率。</p><aside>原版北端和南端换行共 137 帧，其中 137 帧均找到了接近最近的位置，但只有 91 帧同时符合位置与朝向要求。若车辆已驶离记忆带，库里可能根本没有合格图，不能把偏离都归为检索错误。</aside>'
summary=[]
for v in titles:
    sel=[x for k,x in stats.items() if k.startswith(v+'/') and v not in ('cloud','assisted','verified')]
    if not sel:continue
    summary.append([titles[v],str(sum(x['pass_test'] for x in sel))+'/'+str(len(sel)),sum(x['contact'] for x in sel),sum(x['takeovers'] for x in sel),sum(x['teacher'] for x in sel)])
overview=table('驾驶组 分段通过 接触 实际接管帧 专家标签帧',summary)+overview
train_html=''
if metrics:
    def graph(fields):
        mx=1.12*max(m[x] or 0 for m in metrics for x in fields)
        g='<svg viewBox="0 0 470 258">'
        for j in range(5):
            y=215-46*j
            g+=f'<path d="M70 {y}H446" stroke="#d8e4db"/><text x="4" y="{y+4}">{j*mx/4:.3f}</text>'
            g+=f'<text x="{75+j*90}" y="243">{j}</text>'
        for color,field in zip(['#166453','#bc581f'],fields):
            pts=' '.join(f'{80+90*m["epoch"]},{215-184*m[field]/mx}' for m in metrics if m[field]!=None)
            g+=f'<polyline points="{pts}" stroke="{color}" stroke-width="3" fill="none"/>'
        return g+'</svg>'
    chosen=min(metrics[1:],key=lambda m:m['ade'])
    train_html=f"""<h2>LoRA · 验证误差与候选选择</h2>
    <main><article>混合训练损失（绿）／配对验证损失（橙）{graph(['train','val'])}</article><article>验证集 ADE（米）{graph(['ade'])}</article></main>
    <p>第 0 轮是未挂载增量的原版输出。第 {chosen['epoch']} 轮为四个训练轮中验证 ADE 最低的候选。训练集包含角速度纠偏损失，验证只计算完整路点标签，两条损失不宜直接比较高低。</p>"""
    train_html+=table('轮次 训练损失 验证损失 ADE/m 左转 右转 直行 回正 保持静止',[[r['epoch'],round(r['train'],4) if r['train'] else '—',round(r['val'],4),round(r['ade'],4)]+[round(r['skill'][x],4) for x in ['left','right','straight','recover','stop']] for r in metrics])
    train_html+=f"""<p>训练 {sum(not x['val'] for x in trained)} 条，验证 {sum(x['val'] for x in trained)} 条。训练包含 {sum(x['kind']=='online' for x in trained)} 条接管动作。两批数据各按 2 组训练、1 组验证、1 组留出划分。南端换行纠偏参与训练，北端和南向短段未用于此次更新。先前配对留出组已用于诊断，不作为盲测。第 1 轮候选通过偏置出库，但验证 ADE 未优于原版，北端接触计数增加。保留原版，不发布新适配器。</p>"""
page=root/'架构报告/最新流程与代码架构.html'
intro=f"""<a href="../项目报告索引.html">← 项目索引</a><header><b>V8 A　／　实验快照　2026-12-17</b><h1>视觉记忆导航 · 最新流程与代码架构</h1>任务　出库 → 依次巡检第 1、2、3、4 行 → 借第 5 行转场 → 北侧谷仓停靠<p><a href="../回放/{folder}/index.html">多起点闭环、上层核验与训练曲线 ↗</a></p></header>
<nav><a href="#online">驾驶时序</a><a href="#memory">时序记忆</a><a href="#eval">闭环验收</a><a href="#learn">在线纠偏与训练</a><a href="#code">仓库和接口</a></nav>
<h2 id="online">01　两个决策频率</h2>
<main><article><h3>慢系统 · 阶段触发</h3>完整任务通过 DeepSeek 检查当前实拍和局部参考图。最新核验分开当前位置匹配图与下一步驾驶目标图，结合已放行阶段和位置偏差，决定继续或暂停。检查点随历史序列中的入口、出口和转场事件触发，本次采用同步等待。任务顺序与检查点由实验配置给定，不测自由语言解析。四种短程试验关闭云端。</article>
<article><h3>快系统 · 每 0.5 仿真秒</h3>当前图与目标图送入 OmniVLA 图像模态 6。8 个车体路点仅执行第 5 点的跟踪控制，再采新图。云端文本不参与转向，取消两支平均。触发接触、雷达最小有效值低于 0.52 m、测距无效或位置偏离超过 1.8 m 时中断。</article></main>
<aside>模型不负责主动停车。距末端历史位姿 0.46 m 内且索引距末端不超过 2 帧时制动，连续 3 次观测线速度低于 0.055 m/s 且角速度低于 0.1 rad/s 才记录停稳。接管组不计作自主通过。</aside>
<h2 id="memory">02　从指定起点找回视觉上下文</h2>
<article>共 {len(records)} 帧，按出库绕障、接入首行、历史整圈观测顺序拼接。每帧保留时间、图片与历史位置朝向。已知起始位姿，随后用仿真车体速度和角速度积分。首次扫描当前任务范围内的所有历史帧，之后在上一匹配进度后退 2 帧和前进 5 帧之间检索。
<pre>匹配代价 = 位置距离 + 0.38 × 朝向差 + 2 × 最近三帧像素差
前视距离 = max(0.7, 1.65 − 0.55 × 匹配距离 − 0.5 × 朝向差)</pre>
按历史帧间距离累加选择达到前视距离的图像。角度一律按弧度，像素差使用 24×14 RGB。未使用拓扑图、A*、Nav2 或给策略直接下发坐标。仍然依赖历史路线先验、已知起点和仿真里程计，不验证无先验全局定位。</article>
<h2 id="eval">03　同起点分技能验收</h2>{overview}
<h2 id="learn">04　专家标注与离线更新</h2>
<article>短程在线专家组实际标注 368 帧，接管 240 帧。另两次真值辅助任务在本轮训练完成之后才采集，不参与本轮训练。短程测试中的 unseen 指与采集起点存在 0.28 m 横向偏置和 0.10 rad 偏航，环境本身已见。每个起点各采集左转、右转、直行、回正、保持停车，一组共享一张起始图。4 组新增 20 回合，与前批合计 40 回合。新增数据仅落盘前视 JPEG。配对监督按未来 0.2 秒间隔的 8 点轨迹计算。
<p>在线专家读取策略实际访问的状态。偏离超过 0.32 m 或航向差超过 0.32 rad 时接管，二者分别低于 0.18 m 和 0.10 rad 后归还。仅训练模式允许专家读取仿真位置。共 {len(labels)} 帧建议、{sum(r['takeover'] for r in labels)} 帧接管。动作标签独立监督跟踪点转角，不能等同于完整专家路点。</p>
LoRA 从原版重新初始化，末四层 Q/V 与动作头两个线性层，秩 8，学习率 1.2×10⁻⁵。冻结基础模型，按验证 ADE 选候选，分技能闭环决定是否采用。完整任务共三次实跑，均未用于新权重筛选。</article>{train_html}
<h2 id="code">05　代码路径和运行产物</h2>
<code>Graduation-Project-VLA/experiments/third_party/omnivla/</code><br>容器工作目录 <code>/workspace/nav-platform/data/omnivla/</code>，上游位于 <code>third_party/OmniVLA/</code>。
"""
intro+='<h3>差异复盘 · 第 2 行南端 249.5 秒</h3><article>双图核验错把前视目标当作当前位置参考，DeepSeek 认为是不同场景并中止。三图版保留历史匹配与前视目标的独立索引。下图来自辅助诊断组。</article><div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px">'+''.join('<div><img src="../回放/'+folder+'/'+src+'">'+title+'</div>' for src,title in [('assisted/mission/14970.jpg','现场实拍'),('field/full204.5.jpg','当前位置匹配图'),('field/full210.5.jpg','未来目标图')])+'</div>'
intro+=table('模块 功能 产物与用途',[
 ['expand.py · expand.sh','同一起点重置与分支专家采集','A/results.jsonl，接触与停稳检查'],
 ['label_more.py','检查起始误差，生成多目标监督','balanced.jsonl、views/'],
 ['field.py','合并观测、滑窗检索和前视选图','field/index.json，x、y、yaw、stamp、frame'],
 ['field_server.py · decode.py','图像策略与局部速度解码','Unix socket，wp、v、w、bearing'],
 ['make_field.py · field.sh','独立驾驶、接管与安全终止','trace.jsonl，当前帧、匹配、目标、命令、接管和结束原因'],
 ['mission_review.py','云端阶段检查与全程核验','reviews.jsonl，阶段、决定、请求 ID、图像证据描述'],
 ['field_train.py · fit.sh','动作标签和轨迹标签分开求损失','split.json、metrics.jsonl、chosen.pt'],
 ['pack_field.py · field_report.py','缩略图导出、实走审计与本地回放','audit.json、online.jsonl、最新流程页']])
intro+='<article><code>data/qa/omni_more_lvzw3h4s/</code> 存放本轮运行结果。<code>base/、coach/、candidate/、cloud/</code> 分别对应原版、在线纠偏、新适配器、完整任务。原始全尺寸图片保留在容器，桌面实走图按 360 像素宽导出。任务结果仅限 V8 A，已见场景中偏置起点不代表全新场景泛化。</article>'
viewer='''<a href="../../架构报告/最新流程与代码架构.html">← 最新流程与代码架构</a>
<header><b>V8 A　／　同起点复测</b><h1>多起点记忆导航与四行任务</h1>切换任务与组别，或点击阶段按钮跳转。图中虚线显示其他组到当前时刻的实走轨迹。</header>
<article><select id="caseId"></select> <select id="mode"></select> <button id="play">播放</button> <input type="range" min="0" value="0" id="seek" style="width:40%"> <b id="ts"></b></article>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px"><article><b>车载前视图</b><img id="cam"><span id="actual"></span></article><article><b>当前位置历史匹配</b><img id="matched"><span id="matchtext"></span></article><article><b>送入模型的参考图</b><img id="target"><span id="reference"></span></article></div><div id="jumps"></div>
<main><article><canvas width="510" height="490" id="map"></canvas><small>北向上。灰点为历史记忆，绿色为实走，红色为接管，紫色为预测。蓝色表示匹配的历史车头，橙色是参考图位置。蓝色虚线为原版短程，棕色虚线为其他组同期轨迹。</small></article><article><h3>逐帧证据</h3><div id="reading"></div><h3>上层与终止事件</h3><div id="event"></div></article></main>'''
viewer+=overview+train_html+'<h2>阶段核验</h2>'+table('分组 秒 任务阶段 是否放行 理由',[[e['group'],e['t'],e['stage'],'暂停' if e['halt'] else '继续',e.get('answer',{}).get('reason',e.get('error',''))] for e in reviews])
viewer+='<p><a href="audit.json">分组指标</a>　<a href="online.jsonl">在线标注</a>　<a href="balanced.jsonl">新增配对清单</a>　<a href="metrics.jsonl">逐轮训练记录</a></p>'
viewer+='<script>const D='+dump(runs)+',cases='+dump(cases)+',titles='+dump(titles)+',mem='+dump(records)+',reasons='+dump(reason)+';'
viewer+="""
const $=id=>document.getElementById(id),cs=$('caseId'),md=$('mode'),bar=$('seek'),btn=$('play'),ctx=$('map').getContext('2d');
for(const [k,v] of Object.entries(cases))if(Object.keys(D).some(n=>n.endsWith('/'+k)))cs.add(new Option(v,k));
function init(){md.innerHTML='';for(let [k,v] of Object.entries(titles))if(D[k+'/'+cs.value])md.add(new Option(v,k));bar.value=0;show()}
function show(){let key=md.value+'/'+cs.value,a=D[key];if(!a)return;bar.max=a.length-1;let j=+bar.value,r=a[j],m=r.match,g=mem[m.goal],q=mem[m.match],f=n=>n.toFixed(2),ang=a=>Math.round(a*180/Math.PI)+'°',diff=(a,b)=>Math.atan2(Math.sin(a-b),Math.cos(a-b));
$('ts').textContent=r.t+' / '+a.at(-1).t+' s';$('cam').src=key+'/'+r.frame;$('target').src='field/'+g.frame;
$('matched').src='field/'+q.frame;$('matchtext').textContent='#'+m.match+' · 航向 '+ang(q.yaw);$('actual').textContent='实走 ('+f(r.x)+', '+f(r.y)+')　航向 '+ang(r.yaw);
$('reference').textContent='目标 #'+m.goal+'　航向 '+ang(g.yaw)+'　前视 '+f(m.horizon)+' m';
$('reading').innerText=['匹配 #'+m.match+'　历史航向 '+ang(q.yaw),'车头相对历史方向 '+ang(diff(r.yaw,q.yaw)),'估计偏差 '+f(m.gap)+' m　实测 '+f(Math.hypot(r.x-q.x,r.y-q.y))+' m','模型指令 v / ω　'+(r.pred.wp?f(r.pred.v)+' / '+f(r.pred.w):'无'),'在线专家　'+(r.teacher?r.teacher.map(f).join(' / '):'未启用'),r.takeover?'专家接管':'独立执行或等待',reasons[r.status]].join(String.fromCharCode(10));
if($('jumps').dataset.key!==key){$('jumps').dataset.key=key;$('jumps').innerHTML='';a.forEach((u,i)=>{if(!u.event)return;let b=document.createElement('button');b.textContent=u.t+'s '+u.event.stage;b.onclick=()=>{bar.value=i;show()};$('jumps').append(b)})}
let e=a.slice(0,j+1).findLast(q=>q.event)?.event;
$('event').innerText=e?e.stage+' · '+(e.halt?'暂停':'放行')+' '+(e.answer?.reason||e.error)+' '+(e.request_id||''):'此处未调用云端';
let all=Object.keys(D).filter(k=>k.endsWith('/'+cs.value)).flatMap(k=>D[k]),lo=Math.min(...all.map(x=>x.x)),hi=Math.max(...all.map(x=>x.x)),bot=Math.min(...all.map(x=>x.y)),top=Math.max(...all.map(x=>x.y)),s=Math.min(440/(hi-lo+4),420/(top-bot+4)),X=x=>255+s*(x-(lo+hi)/2),Y=y=>245-s*(y-(top+bot)/2);
ctx.fillStyle='#f3f6f2';ctx.fillRect(0,0,510,490);
function line(u,v,c,w){ctx.beginPath();ctx.moveTo(X(u.x),Y(u.y));ctx.lineTo(X(v.x),Y(v.y));ctx.strokeStyle=c;ctx.lineWidth=w;ctx.stroke()}
function dot(u,c,b){ctx.beginPath();ctx.arc(X(u.x),Y(u.y),b,0,7);ctx.fillStyle=c;ctx.fill()}
for(let x of [-9.25,-5.15,0,5.15,9.25])line({x,y:-6.5},{x,y:17.5},'#e4eadf',s*1.7)
for(let u of mem)dot(u,'#a5b4b2',2);
ctx.setLineDash([3,3]);for(let b of ['base','candidate','cloud','assisted','verified'])if(md.value!=b){let z=D[b+'/'+cs.value]||[];for(let i=1;i<z.length&&i<=j;i++)line(z[i-1],z[i],b=='base'?'#3d5481':'#9a722e',2)}
ctx.setLineDash([]);for(let i=1;i<=j;i++)line(a[i-1],a[i],a[i-1].takeover?'#c34932':'#167255',4);
for(let [z,c] of [[q,'#2871c6'],[r,'#165642']]){dot(z,c,5);line(z,{x:z.x+20*Math.cos(z.yaw)/s,y:z.y+20*Math.sin(z.yaw)/s},c,3)}
dot(g,'#d98420',5);for(let [x,y] of r.pred.wp||[])dot({x:r.x+.1*(x*Math.cos(r.yaw)-y*Math.sin(r.yaw)),y:r.y+.1*(y*Math.cos(r.yaw)+x*Math.sin(r.yaw))},'#8e4aa5',2)}
let timer;btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='播放';return}if(bar.value==bar.max)bar.value=0;btn.textContent='暂停';timer=setInterval(()=>{bar.stepUp();show();if(bar.value==bar.max)btn.click()},140)};
cs.onchange=init;md.onchange=bar.oninput=show;cs.value=D['cloud/mission']?'mission':'southbound';init();if(D['verified/mission']){md.value='verified';show()}</script>"""
idx=root/'项目报告索引.html'
s=idx.read_text()
if folder not in s:idx.write_text(s.replace('最新流程与代码架构 ↗</a></h2>','最新流程与代码架构 ↗</a></h2><p><a href="回放/'+folder+'/index.html">多起点视觉记忆 · 纠偏、LoRA 曲线与四行任务</a></p>',1))
intro+='<h2>06　实验下一步</h2><article>先在北端同一偏置起点，对照原始里程计和独立校正定位，保持原版权重、图像目标和控制逻辑一致。对换行增加入口航向核验，避免索引到达而车头仍朝横向。新的回正样本应包含模型失误后的实际未来轨迹；用转弯接触、终点误差和分技能通过率共同决定是否切换权重。</article>'
top="""<aside><b>自主组完成 1/4 行，辅助组完成 4/4 行。</b> 自主组在 174.5 秒换行失配。三图核验组使用仿真真值定位，在线专家接管 809 / 1283 帧（63.1%）。644.5 秒在北侧谷仓停稳，距历史停车目标 0.40 m，无接触。两组均使用冻结原版。三图核验尚未在无专家模式复测。</aside>"""
viewer=viewer.replace('</header>','</header>'+top,1)
intro=intro.replace('</header>','</header>'+top,1)
for path,content in [(page,intro),(p/'index.html',viewer)]:
    path.write_text('<!doctype html><title>'+('最新流程与代码架构' if path==page else folder)+'</title>'+style+content)
print(scores,coverage,len(labels))
