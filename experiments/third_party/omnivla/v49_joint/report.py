import json,sys,os,re
from pathlib import Path
os.chdir(sys.argv[1])
def get(key):return json.load(open(key+'.json'))
old,new=get('old'),get('new')
assert old.keys()==new.keys()
s='''<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V4.9 驾驶验收</title><style>
body{background:#f4f5ee;color:#173932;font:17px/1.7 system-ui;max-width:900px;padding:4vw;margin:auto}h1{font-size:clamp(30px,5vw,48px);line-height:1.2}h2{margin-top:2em}section{padding:20px;background:white;border-radius:14px;margin:12px 0}b,a{color:#006754}strong{color:#ad411b}meter{width:33%;height:24px}img{width:min(100%,560px);display:block}input{width:65%}button{padding:8px}td,th{padding:6px;text-align:left;border-bottom:1px solid #ddd}table{width:100%}code{overflow-wrap:anywhere}</style>
<a href="../index.html">← V4 研究记录</a>　/　2026.12.22　·　ISAAC SIM
<h1>大角度转入提高到 9/10</h1>
<section><b>同起点闭环通过 74/76，上一版 69/76。</b> 农业任务 58/60，短动作 16/16。未检测到物理碰撞。<strong>复合制动指令仍有误转风险。</strong> 保留为仿真候选，暂不接入上层。</section>
<h2>同一组 C 场景回归</h2>每项按成功回合计数。农业任务要求距目标不超过 30 厘米，航向误差不超过 15°，低速保持至少 1 秒。C 已重复使用，不能据此估计未知场景成功率。
<section><table><tr><th>任务</th><th>V4.8 原权重</th><th>V4.9</th></tr>'''
for k,n in zip('straight lat yaw combo entry turn short'.split(),'直行 横移恢复 偏航恢复 组合恢复 入行 转弯 短动作'.split()):
 s+='<tr><td>'+n+'</td>'
 for data in (old,new):
  a=[v[1] for v in data.values() if v[0]==k];c=a.count('success')
  s+=f'<td><meter max="{len(a)}" value="{c}"></meter> {c}/{len(a)}</td>'
 s+='</tr>'
s+='''</table></section><h2>看车辆在哪里出错</h2>拖动进度条查看 2 Hz 前视记录，时间按仿真秒计。'''
for key,title in [('C113','C11 · 恢复成功，左转入行后距终点 20 厘米。'),('C553','C55 · 新增失败。组合纠偏不足，停稳后仍相距 37 厘米，38 秒超时。应补外侧通道纠偏与停车前回正。'),('C593','C59 · 两版均失败。模型识别为左转，实际航向仅改变约 1.6°，横向误差超过 1.25 米。应补外侧入弯和迟转恢复。')]:
 frames=sorted(str(p) for p in Path().glob(key+'_*.jpg'))
 assert len(frames)==len(get(key)['frames'])
 times=[round(f[0]/60,2) for f in get(key)['frames']]
 s+=f'''<section>{title}<img src="{frames[0]}" alt="前视回放"><button onclick="let i=this.nextElementSibling;if(this.timer){{clearInterval(this.timer);this.timer=0;this.innerText='播放';return}} this.innerText='暂停';this.timer=setInterval(()=>{{i.value=(+i.value+1)%(+i.max+1);i.oninput()}},250)">播放</button> <input type=range min=0 max={len(frames)-1} value=0 oninput="this.parentNode.querySelector('img').src='{key}_'+this.value.padStart(3,'0')+'.jpg';this.nextElementSibling.textContent={times}[this.value]+' 秒'"><span>0 秒</span></section>'''
s+='''<h2>制动与语言</h2><section>常规回归与诊断 33/33 意图正确。4 条立即制动均首帧下发零速，初速约 0.22–0.23 m/s，最大净位移 1.14 厘米以内。<p><strong>额外压力测试仅 17/24，制动意图正确 8/12，首帧零速仅 7/12。另有一条识别正确仍输出 0.072 m/s。</strong> 固定同一运动中观测，仅测首帧。下列误判说明方向词可能压过否定语义。保留简单指令，补成对否定样本和独立制动保护，再做新布局盲测。</p><table><tr><th>误判指令</th><th>期望</th><th>输出</th></tr>'''
for txt,i,j,*_ in get('stress'):
 if i!=j:s+=f'<tr><td>{txt}</td><td>{["左转","右转","直行","停车"][i]}</td><td>{["左转","右转","直行","停车"][j]}</td></tr>'
s+='''</table></section><h2>采集和训练</h2>
新增 A 256、B 64，专家成功 320/320。转弯 80、入行 60、欠转和过转各 40、变距离停车 40、同起点不同任务 60。恢复任务从弧线上的偏航状态起步。四相机同步采样、2160 束雷达、60 Hz 轨迹与碰撞检查，使用 NPZ 专用格式。整段图像哈希无重复，相似环境仍可能重叠。新增 8356 帧，左右角速度超过 ±0.1 rad/s 各 1195、1133 帧，零速指令 872 帧。
<p>合并后训练 12132 帧，验证 3093 帧。冻结 OmniVLA 编码器，继续训练 V4.8 共享头。当前前三视角加前视历史、车速、角速度、相对航向、距离进度和语言。农业停车依赖给定目标距离。采用转向加权采样、曲率及连续航向监督。保留内存结构化状态，无记忆检索。验证每 250 步一次，最优 6750 步，8750 步早停。</p>
<section>综合验证损失　低为优　·　250 → 8750 步'''
vals=[float(r.split()[1]) for r in open('train.log') if re.match(r'^\d+ 0\.\d+ ',r)]
assert len(vals)==35
points=' '.join(f'{10+i*21},{12+128*(v-min(vals))/(max(vals)-min(vals))}' for i,v in enumerate(vals))
s+=f'<svg viewBox="0 0 740 155"><polyline fill="none" stroke="#087861" stroke-width="3" points="{points}"/></svg>{vals[0]:.4f} → 最优 {min(vals):.4f}</section>'
s+='<p>act 容器目录 <code>/workspace/nav-platform/data/qa/v49_joint_1222/</code>，原始数据位于 raw/。</p>'
for key in ['manifest.json','old.json','new.json','language.json','stress.json','train.log','best.pt']:
 s+=f'<a href="{key}">{key}</a>　'
Path('index.html').write_text(s+'</html>')
