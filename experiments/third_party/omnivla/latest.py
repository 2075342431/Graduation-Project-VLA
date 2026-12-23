from pathlib import Path
import json,collections,html,sys
root=Path.home()/'桌面/nav-vla'
p=root/'架构报告/最新流程与代码架构.html'
d=root/'回放/OmniVLA微调对照'
d.mkdir(exist_ok=True,parents=True)
style="""<meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><style>body{background:#f4f6f1;color:#193e36;font:16px/1.65 system-ui;max-width:1080px;margin:4% auto;padding:0 16px}a{color:#12604f}h1{font-size:clamp(26px,4vw,40px);line-height:1.25}section,article{border-radius:16px;padding:20px;background:white;margin:14px 0}section{background:#144b41;color:#fff}main{display:grid;grid-template-columns:1fr 1fr;gap:14px}b{color:#126653}small{color:#51645f}code{overflow-wrap:anywhere}aside{padding:14px;border-left:4px solid #db9844;background:#fff6e8}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;border-bottom:1px solid #dee7e0}svg{width:100%}@media(max-width:740px){main{display:block}}</style>"""
def lines(f):return [json.loads(s) for s in (d/f).read_text().splitlines()] if (d/f).exists() else []
metrics=lines('metrics.jsonl')
cases=lines('results.jsonl')
split=json.loads((d/'split.json').read_text()) if (d/'split.json').exists() else []
best=min(metrics,key=lambda m:m['ade']) if metrics else None
status=html.escape(sys.argv[1])
links='　'.join(f'<a href="../回放/OmniVLA微调对照/{file}">{label}</a>' for file,label in [('training.html','训练与验证曲线'),('index.html','同任务回放')] if file=='training.html' and metrics or (d/file).exists())
p.write_text('<!doctype html><title>最新流程与代码架构</title>'+style+f"""
<a href="../项目报告索引.html">报告索引</a>　/　当前配置　{links}
<h1>农业导航 · 最新流程与代码架构</h1>
<section>V8 A　/　车库出发 → 依序巡检 1、2、3、4 行 → 北侧谷仓停靠<br>{status}</section>
<h2>01　单回合如何运行</h2>
<article><b>任务输入</b>　当前试验固定四行任务。上层接收任务阶段、当前前视图、最多两张历史实拍和近期核验结果。推理不输入拓扑图、参考轨迹或仿真坐标。</article>
<main><article><b>慢系统 · DeepSeek</b><p>按阶段从专家图像与地标记忆召回候选 → 图像编号 → 核验现场、目标方向与进度 → 返回目标图编号和英文动作指令。</p>每 6 仿真秒发起一次，初次等待回复。后续与驾驶并行，最多沿用旧指令 2 仿真秒，超出时同步等待。越界重问一次，持续无证据则结束试验。</article>
<article><b>快系统 · OmniVLA</b><p>同一权重分别读取前视图＋英文指令、前视图＋目标图。各输出 8 个局部路点 → 两支等权平均 → 跟踪第 5 点 → 底盘。</p>相机每 0.5 仿真秒更新。雷达或接触保护可中断执行。仿真坐标记录在日志，供复盘使用。</article></main>
<aside>进度反馈　连续选中相同图片且未报告沿行时临时排除该图。连续 3 次丢失或 16 次只接近不推进则停车。巡行切换需出现入行、至少两次穿行、出行证据。该判断依赖视觉模型，需独立核对实走轨迹。</aside>
<h2>02　训练如何进入执行</h2>
<article>四相机几何专家采集 → 接触与终点检查 → 按整回合分层拆分 → 前视图、英文指令或未来目标图 → 监督学习未来 8 个位姿 → 验证集平均位移误差选权重 → 加载适配器复测。
<p>标签来自仿真位姿，每 0.2 秒一点。LoRA 秩 8，缩放系数 2，覆盖语言主干末四层 Q/V 投影和动作头两层。原权重冻结。当前不联合编码四路图像，不在线更新权重。</p></article>
<h2>03　代码仓库</h2><small>本地 Graduation-Project-VLA · act 容器内 /workspace/nav-platform</small>
<article><code>scripts/research/v2/</code>　四视角采集、旧数据与决策记录<br>
<code>scripts/research/v8_p2/appearance_trials/vision.py</code>　视觉接口<br>
<code>third_party/OmniVLA/</code>　上游推理、骨干与动作头<br>
<code>experiments/third_party/omnivla/</code>　当前实验源码
<ul><li>collect.sh、expert.py　补采与成功筛选</li><li>data.py、train.py、adapters.py　标签、训练与适配器</li><li>progress.py、recall.py　候选筛选与进度核验</li><li>memory_gen.py、adapted.sh、adapted.py　仿真入口与推理服务</li><li>compare.py、latest.py　对照回放与本页</li></ul>
<code>data/omnivla/</code>　远端部署副本、环境、原版权重与运行指针<br>
<code>data/qa/</code>　采集、拆分清单、适配器和复测日志</article>""")
idx=root/'项目报告索引.html'
s=idx.read_text()
if p.name not in s:idx.write_text(s.replace('<main>','<main><h2><a href="架构报告/'+p.name+'">最新流程与代码架构 ↗</a></h2>',1))
if not metrics:quit()
def plot(keys):
    limit=max(m[key] or 0 for key in keys for m in metrics)*1.15
    g='<svg viewBox="0 0 520 280">'
    for i in range(5):
        y=230-50*i
        g+=f'<path d="M65 {y}H490" stroke="#d6ded9"/><text x="4" y="{y+5}">{limit*i/4:.3f}</text>'
    for m in metrics:g+=f'<text x="{64+100*m["epoch"]}" y="260">{m["epoch"]}</text>'
    for key,color in zip(keys,['#126653','#cc7215']):
        pts=' '.join(f'{70+100*m["epoch"]},{230-200*m[key]/limit}' for m in metrics if m[key]!=None)
        g+=f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/>'
    return g+'</svg>'
table=''
for mode in ['bypass','turn','entry','follow','recover','exit']:
    rows=[r for r in cases if r['mode']==mode]
    a=[r for r in split if r['mode']==mode]
    table+=f'<tr><td>{dict(bypass="绕障",turn="开放区转向",entry="入行",follow="沿行",recover="回正",exit="出行")[mode]}</td><td>{sum(r["status"]=="success" for r in rows)}/{len(rows)}</td><td>{sum(not r["val"] for r in a)}</td><td>{sum(r["val"] for r in a)}</td></tr>'
(d/'training.html').write_text('<!doctype html><title>LoRA 训练记录</title>'+style+f"""<a href="../../架构报告/{p.name}">最新架构</a>　<a href="index.html">对照回放</a>
<h1>OmniVLA · LoRA 微调</h1><section>原版验证 ADE {metrics[0]['ade']:.4f} m → 最佳 {best['ade']:.4f} m　/　第 {best['epoch']} 轮</section>
<main><article><b>加权绝对误差 · 绿训练 / 橙验证</b>{plot(['train','val'])}</article><article><b>验证 ADE · 米</b>{plot(['ade'])}</article></main>
第 0 轮为冻结原版，横轴为轮次。训练损失按更新过程记录，验证指标在轮末计算。ADE 为未来 8 点的平均平面位移误差。
<article><table><tr><th>轮次</th><th>训练损失</th><th>验证损失</th><th>ADE (m)</th></tr>"""+''.join('<tr>'+''.join('<td>'+('—' if x is None else str(round(x,5)))+'</td>' for x in m.values())+'</tr>' for m in metrics)+f"""</table></article>
<h2>采集与抽样</h2><article>共 {len(cases)} 个新回合。合并旧示范后按回合拆分，训练 {len(set(s['episode'] for s in split if not s['val']))} 回合，验证 {len(set(s['episode'] for s in split if s['val']))} 回合。每个新增成功回合最多抽 12 个时刻，旧数据每回合抽 1 个。<table><tr><th>技能</th><th>新增合格/采集</th><th>训练样本</th><th>验证样本</th></tr>{table}</table></article>
<aside>新采集来自 V8 A。绕障为固定拖拉机附近的扰动起步，角度入行为南侧入口。验证与训练共享场景，不能据此推断陌生农场表现。语言标签从专家未来转向生成，目标图来自同一回合的未来帧，实跑则依赖上层检索。</aside>""")
