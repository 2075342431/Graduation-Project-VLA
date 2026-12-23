"""Build an offline synchronized player and the desktop architecture page."""
import json
import math
import statistics
import shutil
from pathlib import Path
from report_helpers import table, dump
from v3_display import coverage_of, dist, outcomes, page

root = Path.home()/'桌面/nav-vla'
folder = root/'回放/V3三组驾驶架构对照'
memory = folder/'field'
if not memory.exists():
    shutil.copytree(folder.parent/'多起点记忆与四行验收/field', memory)
bank = json.loads((memory/'index.json').read_text())
names = {'assisted':'A · 专家辅助','pure_vlm':'B · Astra 直驾','collaborative':'C · 分层协同'}
runs = {}
summary, performance, alignment = [],[],[]
for mode,title in names.items():
    path = folder/mode
    rows = list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
    runs[mode]=rows
    last=rows[-1]
    assert last['status'] in outcomes
    assert all(len(r['views'])==4 and all((path/f).is_file() for f in r['views']) for r in rows)
    assert mode=='assisted' or not any(r['takeover'] or r['teacher'] for r in rows)
    events = [r['event'] for r in rows if r['event']]
    attempts = [a for e in events for a in e['attempts']]
    coverage = coverage_of(rows)
    length = sum(dist(a,b) for a,b in zip(rows,rows[1:]))
    target = bank[json.loads((path/'start.json').read_text())['end']]
    count = sum(r['takeover'] for r in rows)
    teachers = sum(r['teacher'] is not None for r in rows)
    takeover = f'{count}/{teachers} · {count/teachers:.2%}' if teachers else '关闭'
    summary.append([title,outcomes[last['status']],' / '.join(map(str,coverage)),takeover,last['contacts'],
                    f'{length:.1f}',f'{dist(last,target):.2f}',last['t'],round(last['wall'])])
    performance.append([title,len(events),sum('answer' in e for e in events),len(attempts),
                        round(statistics.mean(a['seconds'] for a in attempts),2),
                        sum((a.get('usage') or {}).get('total_tokens',0) for a in attempts),
                        sum(r['match'].get('corrected',False) for r in rows),
                        sum(dist(r,bank[r['match']['match']])>1 or abs(math.remainder(r['yaw']-bank[r['match']['match']]['yaw'],math.tau))>math.pi/4 for r in rows),
                        sum(e.get('answer',{}).get('intent','').startswith('recover') for e in events)])
    directions=[]
    for a,b in zip(rows,rows[1:]):
        intent=a['pred'].get('intent') or ''
        sign=1 if intent.endswith('left') else -1 if intent.endswith('right') else 0
        if sign:
            directions.append((sign*a['control'][1],sign*math.remainder(b['yaw']-a['yaw'],math.tau)/.5))
    if directions:
        alignment.append([title,len(directions),sum(x>.02 for x,y in directions),sum(y>.02 for x,y in directions),
                          sum(y<-.02 for x,y in directions),sum(abs(y)<=.02 for x,y in directions)])
    print(summary[-1],performance[-1])
print(alignment)
metrics=table('驾驶模式 结果 四行分段 接管帧 接触 里程/m 距谷仓停车点/m 仿真秒 墙钟秒',summary)
metrics+='<p>四行依次按 24 个一米分段计数，需方向正确且距行中线小于 1.1 m。接管率分母为有专家判断的帧数。墙钟时间从驾驶循环开始计算，含等待推理。每组一个起点、一次正式运行。</p>'
metrics+=table('驾驶模式 决策事件 有效响应 请求含重试 平均秒/请求 已报告Token 重定位 匹配超差帧 恢复指令',performance)
metrics+='<p>匹配超差以历史匹配点与实车相差超过 1 m 或航向差超过 45° 计，作为可疑匹配提示。未收到用量的请求不计 Token。A 的 DeepSeek 仅作阶段核验。</p>'
metrics+=table('驾驶模式 左右意图帧 同向指令 同向实转 反向实转 近直行',alignment)
metrics+='<p>按每 0.5 秒的当前左右意图统计，含绕行。实转取随后半秒的航向变化，绝对角速度 ≤ 0.02 rad/s 计近直行。组合动作含回正段，单帧不同向不一定代表任务失败。</p>'
analysis="""<aside><b>只有 A 组完成全程，驾驶中有专家接管。</b> B 组连续通过两次换行，在第 3 行连续两次 HTTP 502 后退出。C 组绕过拖拉机后偏离历史位置 1.88 m，达到保护阈值。三组均无碰撞。</aside>
<p>本轮 A 组沿用换行 LoRA。历史接管率为 68.00%，本次开启四相机核验。B 组中断前未发现碰撞或净空护停，后续驾驶能力仍待验证。C 组的转向意图通过选图间接传递，OmniVLA 实际只收到前视图和目标图。第 37 秒上层希望右绕，输出角速度约 +0.021 rad/s，方向相反。单次对照无法分离模型、接口与专家权限的影响。</p>"""
arch=root/'架构报告/最新流程与代码架构.html'
if arch.exists() and 'V3.0' not in arch.read_text() and not arch.with_name('V2末版四行与重定位.html').exists():
    shutil.copy2(arch,arch.with_name('V2末版四行与重定位.html'))
body="""<a href="../项目报告索引.html">← 项目报告索引</a><h1>V3.0　四行巡检驾驶架构</h1>
<a href="../回放/V3三组驾驶架构对照/index.html">打开三组同步回放 ↗</a>
<h2>从车库到北侧谷仓</h2>出库绕行 → 巡 1 行向北 → 2 行向南 → 3 行向北 → 4 行向南 → 借第 5 行北返 → 谷仓停稳。
<article><b>A　辅助驾驶</b><h3>DeepSeek 阶段放行 → 图像目标 → OmniVLA → 专家偏差检查 → 底盘</h3>
DeepSeek Flash 关闭深度思考，阶段变化时检查四视图、匹配与目标。模型每半秒生成八个车体路点，取第五点解码。偏差超过 0.32 m 或目标方向差超过 0.32 rad 时专家接管，回到 0.18 m 和 0.10 rad 以内交回。专家使用真实车位。</article>
<article><b>B　纯 VLM</b><h3>四视图与记忆 → GPT-6.3 Astra · medium → 速度序列 → 底盘 → 新观测</h3>
通过 SSH 反向转发调用本机 8080 接口，等待返回时仿真暂停。每次以任务、阶段、四相机、历史匹配图与目标图、雷达摘要和最近三步反馈重建输入。动作每段以 0.5 秒为单位，总长不超过 3 秒。阶段切换或重定位时刷新。此组只加载视觉索引。</article>
<article><b>C　分层协同</b><h3>DeepSeek 选择意图与候选图 → OmniVLA → 速度控制 → 实测反馈</h3>
候选来自下一帧、动态前视位置及其后两帧。到达候选、偏差增大或最长三秒后重选。减速意图同时缩小线速度和角速度，停车归零。转向意图随选择的图像传递，缺乏显式左右动作约束。两次请求失败则退出。</article>
<h2>共享感知与保护</h2>
<article>四向 RGB 与三维雷达 → 里程积分与仿真航向 → 三帧匹配与 ResNet18 全库重定位 → 动态图像目标。冻结历史序列与权重，绕行与通道顺序含先验。没有拓扑搜索、Nav2、在线更新或 B/C 专家接管。仿真绝对坐标用于事后评分和 A 组专家。<p>底盘约束为前进 0～0.3 m/s、角速度 ±0.3 rad/s，四轮转向按运动学投影。雷达水平环 10 Hz 检查，最小净空低于 0.52 m、前方测距无效、接触或匹配偏差超 1.8 m 时停车。PhysX 完成射线查询且无命中时按量程 25 m 处理。早期三次雷达误停调试已排除。目标索引距末端两帧内且估计距离小于 0.46 m 时本地制动，连续三帧低速核验。单回合上限 860 仿真秒。</p></article>
<h2>本轮结果</h2>"""+analysis+metrics+"""<h2>代码与复现</h2><article>本地 experiments/third_party/omnivla 对应 act 容器 /workspace/nav-platform/data/omnivla。<pre>run_v3.sh → v3_bridge.py     隔离各组 Isaac 入口与输出
v3_service.py → features.py  冻结特征库，A/C 加载同份 chosen.pt
v3_policy.py → Driver.step   图像决策、序列与动作校验
v3_pack.py → v3_report.py    导出四视图、时间线、指标与报告</pre>
在容器目录运行，按模式注入 DEEPSEEK_API_KEY 或 ASTRA_API_KEY。B 组 ASTRA_URL 指向 SSH 转发后的本机 API，正式运行使用回环端口 39187。<pre>bash run_v3.sh assisted
bash run_v3.sh pure_vlm
bash run_v3.sh collaborative
bash run_v3.sh all</pre>本轮目录 /workspace/nav-platform/data/qa/v3_RTHJG9hN。每组保留原图、启动参数、逐帧测量与接口用量。</article>"""
lanes = [
    ('A · 辅助', '阶段核验','动态目标图','OmniVLA','专家检查','四轮转向'),
    ('B · 直驾', 'Astra 看图','动作序列','速度校验','雷达保护','四轮转向'),
    ('C · 协同', 'DeepSeek 选图','视觉子目标','OmniVLA','减速或制动','四轮转向')
]
diagram = '<article><b>任务与观测 ↓</b>　四相机、扫描净空、记忆图像、车辆状态和近期反馈'
for name,*steps in lanes:
    diagram+='<div class="lane"><strong>'+name+'</strong>'+''.join('<span>'+x+'</span>' for x in steps)+'</div>'
diagram+='<b>↶ 执行反馈</b>　底盘更新位姿，下一次观测刷新记忆匹配。雷达和接触保护可中断所有模式。</article>'
diagram+='<style>.lane{display:flex;gap:20px;flex-wrap:wrap;align-items:center;margin:16px 0}.lane span{position:relative;flex:1;min-width:105px;padding:10px 5px;text-align:center;background:#edf3ef;border-radius:6px}.lane:nth-child(3) span{background:#dfeef8}.lane span+span:before{content:"→";position:absolute;left:-18px}</style>'
body=body.replace('<article><b>A　辅助驾驶',diagram+'<article><b>A　辅助驾驶')
arch.write_text(page('最新流程与代码架构',body))
idx=root/'项目报告索引.html'
s=idx.read_text()
if 'V3三组驾驶架构对照' not in s:
    s=s.replace('<main>','<main><h2><a href="回放/V3三组驾驶架构对照/index.html">V3.0 · 四行巡检三组驾驶对照与回放 ↗</a></h2>',1)
    s=s.replace('当前进度 · P2','阶段记录 · P2').replace('2026 年 12 月 15 日','2026 年 12 月 17 日',1)
    idx.write_text(s)
viewer=Path('v3_viewer.html').read_text().replace('<!--RESULTS-->',analysis+metrics)
viewer=viewer.replace('/*PAYLOAD*/',dump(dict(runs=runs,names=names,bank=bank,status=outcomes)))
(folder/'index.html').write_text(page('V3 · 四行巡检对照',viewer))
