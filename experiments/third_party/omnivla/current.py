"""Rebuild the current architecture page and its offline evidence viewer."""
from pathlib import Path
import statistics as st,math,collections,json,html
root=Path.home()/'桌面/nav-vla'
slug='OmniVLA方向诊断与记忆引导'
p=root/'回放'/slug
page=root/'架构报告/最新流程与代码架构.html'
def lines(f):
    return list(map(json.loads,(p/f).read_text().splitlines())) if (p/f).exists() else []
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
style="""<meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{max-width:1190px;margin:0 auto;padding:20px 3% 90px;background:#f5f6f1;color:#183631;font:16px/1.72 system-ui}small{color:#526762}a,b{color:#096752}a{text-underline-offset:4px}header{border-radius:18px;padding:24px 28px;background:#123f38;color:white;margin:16px 0}header b,header a{color:#b6edc7}h1{font-size:clamp(24px,3vw,38px);line-height:1.25;margin:10px 0}h2{margin:38px 0 14px;scroll-margin-top:80px}h3{margin:4px 0 8px}nav{display:flex;gap:22px;overflow:auto;white-space:nowrap;position:sticky;top:0;z-index:1;background:#f5f6f1;padding:12px 0;border-bottom:1px solid #c8dbd0}article,.scroll,details{background:white;padding:15px 19px;border:1px solid #dbe3db;border-radius:13px;margin:10px 0}summary{cursor:pointer;color:#066251;font-weight:bold}.scroll{overflow:auto;padding:0}main,.pair,.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}.cards{grid-template-columns:repeat(4,1fr)}.cards b{display:block;font-size:23px}table{width:100%;border-collapse:collapse;font-size:15px}th,td{text-align:left;padding:11px 14px;vertical-align:top;border-bottom:1px solid #e5ebe5}th{background:#e4eee7;white-space:nowrap}td:first-child{color:#126350;font-weight:600}aside{padding:14px 18px;border-left:4px solid #c78a31;background:#fff2de;margin:12px 0}code,pre{overflow-wrap:anywhere;white-space:pre-wrap;color:#305b72;font-size:14px}img,canvas{width:100%;border-radius:10px}button,select{padding:8px;border:1px solid #bccfc7;border-radius:7px;background:white;color:#174f46}input{width:65%}strong{color:#9d461d}button{cursor:pointer} @media(max-width:760px){main,.pair{display:block}.cards{grid-template-columns:1fr 1fr}td{min-width:85px}td:last-child{min-width:160px}}
</style>"""
def dump(x):return json.dumps(x,ensure_ascii=False).replace('<','\\u003c')
diag=lines('diag.jsonl')
assert len(diag)==192
summary=[]
for variant in ['base','lora']:
    data=[r for r in diag if r['variant']==variant]
    out=[variant]
    for k in (0,4,6):
        pairs=list(zip(data[k::8],data[k+1::8]))
        out.append(str(sum(l['w']>0 and r['w']<0 for l,r in pairs))+'/12')
    out.extend([str(sum(abs(r['w'])<.03 and r['v']>.05 for r in data[2::8]))+'/12',str(sum(r['v']<.055 and abs(r['w'])<.1 for r in data[3::8]))+'/12'])
    summary.append(out)
audit=diag[0]['audit']
for r in diag:
    q=r['audit']
    assert q['vision']==256 and q['action']==32 and q['target']==(256 if r['cmd'].startswith('image') else 0) and all(q['textmask']) and not q['pose']
info=table('模型 短句左右均正确 长句左右均正确 跨视角目标图左右均正确 直行 停车',summary)
labels=lines('balanced.jsonl')
scores=lines('paired_eval.jsonl')
missions={k:lines(k+'/trace.jsonl') for k in ('base','lora','dagger')}
metrics=[]
for name,rows in missions.items():
    if not rows:continue
    z=rows[-1]
    gap=min(math.hypot(r['x']+9.25,r['y']+6.5) for r in rows)
    metrics.append([name,z['status'],z['t'],round(gap,2),z['contacts'],sum(r['takeover'] and bool(r['teacher']) for r in rows),f"{z['x']:.2f}, {z['y']:.2f}"])
results=table('执行方式 结束事件 仿真秒 最近入口距离/m 接触 专家接管帧 末位姿/m',metrics) if metrics else '<aside>纯图像闭环等待仿真结果。</aside>'
per=[]
for skill in ['left','right','straight','recover','stop']:
    for name in ['base','lora']:
        a=[]
        for r in scores:
            if r['mode']!=skill or r['name']!=name:continue
            label=next(l for l in labels if l['id']==r['id'])
            ade=st.mean(math.dist(x[:2],y[:2])*.1 for x,y in zip(label['wp'],r['wp']))
            sign=label['wp'][4][1]
            ok=abs(r['w'])<.03 and r['v']>.05 if skill=='straight' else r['v']<.055 and abs(r['w'])<.1 if skill=='stop' else r['w']*sign>0
            a.append((ok,ade,r['w'],r['v']))
        if a:per.append([skill,name,str(sum(x[0] for x in a))+'/'+str(len(a)),*[round(st.mean(y),4) for y in list(zip(*a))[1:]]])
skills=table('技能 权重 响应符合 平均位移误差/m 均值ω 均值v',per) if per else '同起点采集中'
link='../回放/'+slug+'/'
h='<!doctype html><title>最新流程与代码架构 · 农业导航</title>'+style+f"""
<a href="../项目报告索引.html">← 项目索引</a>　/　当前配置 · V8 A　/　2026-12-17
<header><b>OMNIVLA　/　能力诊断与视觉引导</b><h1>农业导航 · 最新流程与代码架构</h1>
完整目标　车库出发 → 依序巡检 1 至 4 行 → 北侧谷仓停靠<br>
当前验收范围　出库、绕过拖拉机并接入第 1 行。受控实验固定阶段，暂停云端动作指令。<p><a href="{link}index.html">查看诊断与闭环回放 ↗</a>　<a href="../回放/OmniVLA微调对照/training.html">当前适配器训练曲线 ↗</a></p></header>
<nav><a href="#flow">执行流程</a><a href="#diag">P0 接口</a><a href="#memory">P1 记忆</a><a href="#data">P2 数据</a><a href="#repo">仓库与复现</a><a href="#limit">验收边界</a></nav>
<div class=cards><article><b>192</b>固定画面前向次数</article><article><b>78</b>带位姿的观测帧</article><article><b>{len(labels)} / 20</b>同图多目标样本</article><article><b>{len(metrics)} / 3</b>已记录闭环</article></div>
<h2 id=flow>01　从任务到车轮</h2>
<main><article><h3>任务与视觉记忆</h3>任务给定阶段 → 加载历史观测序列 → 速度积分估计位置与车头方向 → 以最近三帧匹配相邻历史时刻 → 选取一张前方参考图。<p>之前使用的 DeepSeek 任务层保留为独立入口。为分离目标图的作用，本轮没有让它生成转向指令，也没有测试自然语言拆解。</p></article>
<article><h3>本地驾驶与保护</h3>当前 RGB 与参考 RGB → OmniVLA 模态 6 → 8 个车身坐标系路点 → 跟踪第 5 点 → 四轮转向底盘 → 新画面。<p>每 0.5 仿真秒重新决策。语言分支、相对坐标、拓扑搜索和双轨迹平均均未进入本轮驾驶。雷达与接触信号保留为保护输入。</p></article></main>
{results}
<article><b>本轮判断</b>　原版在 70.5 秒越过入口，81 秒在行内停车。LoRA 在 40 秒时车头约 70°，原版约 98°，北向为 90°。LoRA 未及时回到行中，43.5 秒估计偏离 1.82 m，超过保护阈值。专家介入后完成该段。停车来自本地末帧核验。优先保留原版纯图像作为对照。</article>
<aside>base 和 lora 是独立纯图驾驶。dagger 是采集模式，有专家接管的成绩不能计入模型成功率。入口最近距离按实走轨迹到 (−9.25, −6.50) 米计算，接近入口不能代替完整入行和巡检。</aside>
<h2 id=diag>02　P0 · 输入是否真正改变动作</h2>
{info}
<aside>两套权重在 12 张画面上收到 Stop 后的解码速度均为 0.30 m/s。不要依赖语言停车。短句变成长句后，左右目标的区分也不稳定。</aside><p>12 个固定画面，4 个取自开放区，8 个取自失败驾驶。每帧 8 条输入 × 2 套权重。左右都给出对应符号才算一对通过。直行要求 |ω| &lt; 0.03 且 v &gt; 0.05，停车要求 v &lt; 0.055 且 |ω| &lt; 0.1。这里只看解码指令，未测物理制动距离。跨视角目标图使用来自不同起点的两张转弯图，只反映敏感性。严格同图对照见 P2。</p>
<article><b>官方接口核查</b><p>上游版本 5182600，权重 NHirose/omnivla-original 第 120000 步。调用官方 data_transformer_omnivla、run_forward_pass 和 L1 动作头。固定随机种子生成占位动作，记录进入语言模型的掩码。</p>
{table('核查对象 本次观察 实际含义',[['模态 7','当前图 256，目标图 0，位姿 0','文本有效。短句和长句分别测方向。'],['模态 6','当前图 256，目标图 256，位姿 0','上游占位 xxxx 生成 No language instruction，不下发转向文本。'],['动作区','32 个动作位置','动作嵌入置零后读取末层隐藏状态，回归 8 × 4 个量。'],['文本区','192 次均未屏蔽有效文本','只能证明输入可见，无法证明模型学会指令。'],['控制器','每点 x、y、朝向余弦和正弦','坐标乘 0.1 m。前向速度按 3x，角速度按 3 atan(y/x)，按比例限至 0.30 m/s 和 0.30 rad/s。']])}</article>
<details><summary>展开查看实际 Token 与掩码</summary><pre>{html.escape(json.dumps([{k:d['audit'][k] for k in ['prompt','ids','textmask','actionmask']} for d in diag[:2]],ensure_ascii=False,indent=1))}</pre></details>
<h2 id=memory>03　P1 · 视觉序列怎样提供目标图</h2>
<article>{table('步骤 输入或参数 输出与限制',[['建库','绕障专家 A000 + 历史 current_01 的局部片段','每帧保存来源、时间、历史 x/y/yaw、JPEG。历史驾驶只截取前段，不能当成功专家标签。'],['定位','已知车库起始位姿 + 仿真速度与角速度积分','不把当前绝对位姿输入策略。速度基于仿真底盘状态，尚未验证真实里程计漂移。'],['召回','匹配索引向后 2 帧、向前 5 帧','位置距离 + 0.38 × 航向差 + 2 × 三帧图像平均绝对差。图像缩至 24 × 14，用轻量像素特征。'],['前视距离','1.65 − 0.55 × 偏离距离 − 0.5 × 航向差','最少 0.7 m。沿历史观测间距累加到前视距离，选对应图。'],['保护','接触、无有效雷达、最小距离低于 0.52 m 或匹配偏差大于 1.8 m','终止试验并记录原因。目标接近末帧且偏差小于 0.45 m 时制动，连续 3 帧低速才报告 held。']])}</article>
<aside>有序历史记忆携带路线先验。这里不构建路网或规划路径，但也不是完全未知环境的探索。当前视觉匹配器没有训练特征编码器，距离和角度权重也尚未标定。</aside>
<h2 id=data>04　P2 · 同图多目标与策略纠偏</h2>
<p>按起点分组重置 Isaac Sim，每组使用同一张起始图，向左、向右、直行、偏置回正、保持停车分别实跑。监督信号取各自未来轨迹，分组隔离，前两组训练、第三组验证、第四组测试。当前权重未用这批数据更新，以下为四组的诊断汇总。</p>
{skills}
<p>转弯、回正按跟踪点相对专家的方向符号评分，直行与停车沿用 P0。ADE 按 8 个未来点的平面距离均值计算。保持停车从静止起步，不能替代行驶中刹停。回正组是一种侧向偏移练习，另看实际策略偏离记录。</p>
<article><b>在线专家怎样介入</b><p>同一观测先保存策略预测，再由仿真真值计算到记忆目标的航向误差。偏差超过 0.4 m 或角度超过 0.43 rad 时启用专家，回落至 0.26 m 和 0.15 rad 内交还。接管期间保留原预测与实际控制。专家数据只进入待审集合，不参与独立驾驶得分。</p></article>
"""
dag=missions['dagger']
teachers=[dict(t=r['t'],frame=r['frame'],policy=r['pred'],teacher=r['teacher'],applied_previous=r['cmd'],takeover=r['takeover'],match=r['match'],review='pending') for r in dag if r['teacher']]
if teachers:(p/'online.jsonl').write_text(''.join(dump(r)+'\n' for r in teachers))
h+=f"""<p>本轮在线标注 {len(teachers)} 帧，其中接管 {sum(t['takeover'] for t in teachers)} 帧。控制标签为 v、ω，不直接混入 8 点路标监督。<a href="{link}online.jsonl">在线标签</a> · <a href="{link}balanced.jsonl">配对清单</a> · <a href="{link}diag.jsonl">推理日志</a></p>
<h2 id=repo>05　仓库目录与数据契约</h2>
<article><code>Graduation-Project-VLA/</code> 对应容器 <code>/workspace/nav-platform/</code>。下列实验代码集中在 <code>experiments/third_party/omnivla/</code>，运行时部署副本在 <code>data/omnivla/</code>。</article>
{table('入口或模块 职责 产物',[
['third_party/OmniVLA/','官方模型、分词、视觉掩码与动作头','仅读取上游代码与冻结权重'],
['load.py · adapters.py · adapted.py','加载处理器、末四层 Q/V 与动作头的秩 8 适配器','原版与第 4 轮 best.pt'],
['diag.py · decode.py','记录主干真实掩码、Token、路点与限速','diag.jsonl'],
['paired.py · pairs.sh','仿真同起点重置、四相机专家采集','A/results.jsonl + 分回合目录'],
['make_pairs.py · eval_pairs.py','组内共享当前帧、校验起点、保存目标与标签','balanced.jsonl · paired_eval.jsonl'],
['index_seq.py · sequence.py','建立时序记忆，融合位置、朝向与近三帧','memory/index.json 与观测 JPEG'],
['image_server.py','仅图像目标模式，Unix socket 推理','8 个路点、速度与角速度'],
['build_seq.py · seq.sh','生成独立仿真入口，分开运行原版、LoRA、接管组','trace.jsonl + 实拍帧'],
['current.py','根据本地证据重建最新架构页和回放','当前页面、离线回放、online.jsonl'],
['progress.py · recall.py','保留云端视觉核验入口','本次隔离实验未调用'],
['data.py · train.py','上一轮训练与验证，当前未续训','split.json · metrics.jsonl · best.pt']])}
<details><summary>展开数据字段和运行位置</summary><pre>memory/index.json
  frame · seq · time · x · y · yaw   历史相机位姿，米与弧度
trace.jsonl
  match.match / goal / gap / horizon   匹配编号、目标编号、偏差、前视距离
  match.odom   积分里程计，独立于复盘用 x/y/yaw
  pred.wp / pred.v / pred.w   当前模型输出
  cmd   当前帧之前的实际限速指令
  teacher / takeover   在线专家建议与接管开关
balanced.jsonl
  current / target / source / wp / group / split
  组内固定输入，source 为重置后各自原图。起点位置与航向重置误差均小于 0.04 m / rad，原图像素平均绝对差最大约 11.74（0–255）。保留 pixel_mae 便于检查渲染差异。
运行位置
  act → isaac-sim-601 → /workspace/nav-platform/data/omnivla
  pairs · base.seq · lora.seq · dagger.seq 分别保存实际路径
  运行脚本使用已有的 v21_bridge.py 与 omni_probe.py
  <code>{html.escape((p/'runs.txt').read_text() if (p/'runs.txt').exists() else '')}</code></pre></details>
<h2 id=limit>06　哪些结论还不能下</h2>
<aside>每个权重只跑单起点。上述指标不代表跨场景成功率。当前没有完整四行巡检验收，未发布新权重。固定指令对照不能单独确定语言弱响应来自预训练、微调还是任务分布。纯图像实验要单独考察视觉检索、里程计先验与策略误差。</aside>"""
page.write_text(h)
viewer='''<!doctype html><title>方向诊断与记忆引导 · 实验回放</title>'''+style+f"""
<a href="../../架构报告/最新流程与代码架构.html">← 最新流程与代码架构</a>
<header><b>V8 A　/　固定起点</b><h1>出库、绕障与第 1 行接入</h1>仅向策略发送前视图与目标图。切换试验组，在同一时刻比较车载画面与召回的记忆。</header>
{results}
<article><select id="sel"></select> <button id="play">播放</button> <input type="range" min="0" value="0" id="bar"><b id="time"></b><br>跳到接管起点　<button onclick="jump(8.5)">8.5 s</button> <button onclick="jump(30)">30 s</button> <button onclick="jump(43)">43 s</button> <button onclick="jump(75.5)">75.5 s</button></article>
<main><article><b>当前实拍</b><img id="rgb"><span id="state"></span></article><article><b>检索目标图</b><img id="ref"><span id="goal"></span></article></main>
<main><article><canvas id="plot" width="480" height="570"></canvas><small>灰点为历史位置，橙圈为参考图，蓝色为 1 号行入口。绿线为实走，红段为专家接管，紫色为局部预测。北向上。</small></article><article><h3>决策与执行</h3><div id="note"></div><p>未到末帧时，日志中的 timeout 是等待中的默认值。只有末帧状态表示本回合结果。</p><h3>五种动作的响应</h3>{skills}</article></main>
<h2>固定画面 · 切换指令</h2>{info}
<article><select id="frame"></select><div id="commands"></div></article><p>左转为正。方向角取第 5 点，v 与 ω 为送往执行器前的解码值。图像左右目标取自不同实拍起点，受控同起点结果见上表。</p>
"""
gallery='<h2>同画面、不同专家目标</h2><p>每组第 1 张为所有分支共用的当前图，其余为对应目标。图注是模型输出角速度，正为左转，负为右转。保持停车时即便角速度接近零，若仍有前进速度也不合格。</p>'
for i in range(4):
    group=[r for r in labels if r['group']==i]
    if not group:continue
    gallery+=f'<details><summary>起点 {i+1} · {group[0]["split"]}</summary><div class=pair><div><img src="views/{group[0]["id"]}current.jpg">共同输入</div>'
    for r in group:
        turns=' / '.join(f'{z["name"]} {z["w"]:+.3f}' for z in scores if z['id']==r['id'])
        gallery+=f'<div><img src="views/{r["id"]}target.jpg">{r["skill"]}　{turns}</div>'
    gallery+='</div></details>'
viewer+=gallery
viewer+='<script>const runs='+dump(missions)+',mem='+dump(json.loads((p/'memory/index.json').read_text()))+',diag='+dump([{k:r[k] for k in ['variant','cmd','i','v','w','bearing']} for r in diag])+';'
viewer+="""
const $=s=>document.getElementById(s),sel=$('sel'),bar=$('bar'),fr=$('frame'),btn=$('play');
for(const [k,n] of Object.entries({base:'原版',lora:'LoRA',dagger:'LoRA + 在线专家'}))if(runs[k].length)sel.add(new Option(n,k));
function show(){let a=runs[sel.value];if(!a.length)return;bar.max=a.length-1;let j=+bar.value,r=a[j],m=r.match,g=mem[m.goal],s=r.pred;
$('time').textContent=r.t.toFixed(1)+' s';$('rgb').src=sel.value+'/'+r.frame;$('ref').src='memory/'+g.frame;
$('state').textContent='实走 ('+r.x.toFixed(2)+', '+r.y.toFixed(2)+') m';$('goal').textContent=g.seq+' ／ '+g.time+' s · 目标 #'+m.goal;
$('note').innerText='历史匹配 #'+m.match+' → 目标 #'+m.goal+'\n前视 '+m.horizon.toFixed(2)+' m · 匹配偏差 '+m.gap.toFixed(2)+' m\n模型 v / ω　'+(s.wp?s.v.toFixed(2)+' / '+s.w.toFixed(3):'无')+'\n专家 v / ω　'+(r.teacher?r.teacher.map(x=>x.toFixed(2)).join(' / '):'无')+'\n'+(j===a.length-1?r.status:r.takeover?'专家接管':'未接管');
let c=$('plot').getContext('2d'),X=x=>240+20*(x+11),Y=y=>20-20*y;
c.fillStyle='#f4f7f5';c.fillRect(0,0,480,570);
function dot(x,y,col,size){c.beginPath();c.fillStyle=col;c.arc(X(x),Y(y),size,0,7);c.fill()}
for(let q of mem)dot(q.x,q.y,'#b9c6c4',3);dot(-9.25,-6.5,'#2273c8',6);dot(g.x,g.y,'#e29431',7);
for(let i=1;i<=j;i++){let u=a[i-1],v=a[i];c.beginPath();c.moveTo(X(u.x),Y(u.y));c.lineTo(X(v.x),Y(v.y));c.lineWidth=4;c.strokeStyle=u.takeover?'#be4435':'#126653';c.stroke()}
let h=Math.cos(r.yaw),b=Math.sin(r.yaw);for(let [x,y] of s.wp||[])dot(r.x+.1*(h*x-b*y),r.y+.1*(b*x+h*y),'#8246c3',2);dot(r.x,r.y,'#133c33',6)}
function jump(sec){sel.value='dagger';bar.max=runs.dagger.length-1;bar.value=sec*2-1;show()}
bar.oninput=sel.onchange=show;show();let t;btn.onclick=()=>{if(t){clearInterval(t);t=null;btn.textContent='播放';return}if(bar.value==bar.max)bar.value=0;btn.textContent='暂停';t=setInterval(()=>{bar.stepUp();show();if(bar.value==bar.max)btn.click()},180)};
for(let i=0;i<12;i++)fr.add(new Option(i<4?'开放区 '+(i+1):'出库 '+[20.5,26.5,32.5,38.5,44.5,50.5,62.5,68.5][i-4]+' s',i));
fr.onchange=()=>{$('commands').innerHTML='<table><tr><th>权重</th><th>输入</th><th>角度°</th><th>v</th><th>ω</th></tr>'+diag.filter(q=>q.i==fr.value).map(q=>'<tr><td>'+q.variant+'</td><td>'+q.cmd+'</td><td>'+q.bearing.toFixed(2)+'</td><td>'+q.v.toFixed(3)+'</td><td>'+q.w.toFixed(3)+'</td></tr>').join('')+'</table>'};fr.onchange();
</script>""".replace(" m\n模型"," m\\n模型").replace("+'\n前视","+'\\n前视").replace("+'\n专家","+'\\n专家").replace("+'\n'+","+'\\n'+")
(p/'index.html').write_text(viewer)
idx=root/'项目报告索引.html'
s=idx.read_text()
if slug not in s:idx.write_text(s.replace('最新流程与代码架构 ↗</a></h2>','最新流程与代码架构 ↗</a></h2><p><a href="回放/'+slug+'/index.html">P0–P2 · 方向响应、纯图像导航与在线纠偏回放</a></p>',1))
print(summary,metrics,per)
