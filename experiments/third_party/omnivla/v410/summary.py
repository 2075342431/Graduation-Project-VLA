import json,csv,numpy as np,math
from pathlib import Path
from PIL import Image
from collections import Counter
names=dict(zip('straight lat yaw combo entry turn'.split(),'直行 横向纠偏 偏航恢复 组合纠偏 入行 地头转入'.split()))
data={};pairs={};rows=[];alignment=[]
for folder in ['final','opt','chain']:
 for f in sorted(Path(folder).glob('*.json')):
  if not (f.stem[0] in 'DEF' and (len(f.stem)==4 or 'swap' in f.stem)):continue
  a=json.loads(f.read_text());k=a['id'];swap='swap' in k
  times=[p[0] if swap else p[0]/60 for p in a['commands' if swap else 'frames']]
  if swap and a['status']=='alignment':
   p=a['phases'][-1];alignment.append([abs(p[2]-a['target_x'])>.95,abs(math.remainder(p[4]+a['spawn'][2],math.tau))>.35])
  data[str(f.with_suffix(''))]=[times,a['status'],k]
  rows.append([folder,k,'换行' if swap else names[a['skill']],a['status'],a['peak'],a['phases'][-1][0] if swap else round(a['trace'][-1][7],3)])
  if not swap:pairs.setdefault(k,[]).append((a['skill'],a['status']=='success',a['spawn'],a['goal']))
 for f in sorted(Path(folder).glob('[DEF]s??.npz')):
  a=np.load(f);k=f.stem;status=str(a['status']);skill=['短左','短右','短直','制动'][int(k[-1])]
  pairs.setdefault(k,[]).append((skill,status=='success'))
  rows.append([folder,k,skill,status,float(a['peak']),''])
  for i,x in enumerate(a['frames']):Image.fromarray(x[0]).save(f.with_name(k+'_%03d.jpg'%i))
  data[str(f.with_suffix(''))]=[list(np.arange(len(a['frames']))*.5),status,k]
assert len(pairs)==180 and len(rows)==384 and all(len(q)==2 and q[0][2:]==q[1][2:] for q in pairs.values())
for stem,(ts,_,_) in data.items():
 for i in range(len(ts)):
  with Image.open(stem+'_%03d.jpg'%i) as im:im.verify()
print(Counter((x[1],y[1]) for x,y in pairs.values()),Counter(map(tuple,alignment)),max(r[4] for r in rows))
with open('全部结果.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['目录','编号','技能','结果','接触峰值N','终点误差m或换行末阶段']);w.writerows(rows)
s="""<!doctype html><meta charset=utf-8><title>V4.10–12 跨场景驾驶</title><style>body{max-width:870px;margin:4% auto;background:#f3f6f1;font:17px/1.7 system-ui;color:#173c38;padding:2%}td,th{border-bottom:1px solid #c3d5d1;padding:5px 14px;text-align:left}table{width:100%;background:white}select,button{font:inherit;padding:6px}img{width:100%;height:310px;object-fit:contain;background:#112f36}input{width:70%}a,b{color:#06705e}</style>
<h1>跨场景驾驶与连续换行</h1><p>2026-12-22 · Isaac Sim · Ranger · ROS 域 107</p><h2>通过率从 40.0% 提升至 81.1%</h2><p>冻结 V4.9 后在三个新布局测 180 项。D 为六通道，E 更换树种、地色和光照，F 调整行距、植株排列和地头宽度。共享资产，条件有交叉。D 在正式计分前因地面和复位异常调试重跑，调试记录保留在远端。V4.11 在相同任务上复测，结果属于回归。</p><table><tr><th>条件</th><th>V4.10 基线</th><th>V4.11</th><th>净增</th></tr>"""
for k in [*'DEF',*names,'短左','短右','短直','制动','合计']:
 q=[p for i,p in pairs.items() if k in (i[0],p[0][0],'合计')];x,y=[sum(p[j][1] for p in q) for j in range(2)]
 print(k,x,y);s+=f'<tr><td>{names.get(k,k)}</td><td>{x}/{len(q)}</td><td>{y}/{len(q)}</td><td>{y-x:+}</td></tr>'
s+='''</table><p>G 独立补采 48 回合，36 回合 1131 帧训练，12 回合 373 帧验证。混合旧 A 农业示范，冻结主干、语言与速度分支，仅更新视觉投影、融合、路点和转向。按 G 留出组与旧 B 损失之和选择第 1350 步。农业通过 48 → 126，短动作 24 → 20。农业要求距离 ≤ 0.30 m、航向差 ≤ 15° 并停稳 1 秒。</p>
<h2>V4.12 · 相邻换行 4/24</h2><p>采用 V4.11，单回合只复位一次。驶出、转向、横移、再次转向、入行跟随五段之间停车，重置策略历史。固定短直行 1.5 m，未按不同行距自适应。14 次在第二转后未满足横偏 ≤ 0.95 m 且航向差 ≤ 0.35 rad 的要求，6 次短转未达标。仅验证一对相邻行，未接入上层或记忆库。</p>
<h2>全部 384 条前视回放</h2><select id="sel"></select><p id="info"></p><img id="pic"><button id="btn">播放</button> <input id="slider" type="range" min="0" value="0"><span id="clock"></span>
<p><a href="全部结果.csv">逐项 CSV</a>　<a href="opt/train.log">训练日志</a>　<a href="opt/manifest.json">示范清单</a>　<a href="opt/best.pt">V4.11 权重</a></p><p>final 存放冻结基线与场景，opt 存放优化结果和 raw 示范，chain 存放换行。远端目录为 act 容器 /workspace/nav-platform/data/qa/v410_1222/。仿真重建依赖原工程资产与历史特征。</p>
<script>const d='''+json.dumps(data)+'''
const el=id=>document.getElementById(id),sel=el('sel'),sl=el('slider'),btn=el('btn');let timer
for(let k in d)sel.add(new Option(k.split('/')[0]+' · '+d[k][2]+' · '+d[k][1],k))
function show(){el('pic').src=sel.value+'_'+sl.value.padStart(3,'0')+'.jpg';el('clock').textContent=d[sel.value][0][sl.value].toFixed(2)+' s'}
sel.onchange=()=>{sl.max=d[sel.value][0].length-1;sl.value=0;show()};sl.oninput=show;sel.value='chain/Dswap0';sel.onchange();btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='播放'}else{btn.textContent='暂停';timer=setInterval(()=>{sl.value=(+sl.value+1)%(+sl.max+1);show()},250)}}</script>'''
Path('index.html').write_text(s)
for p,prefix in [(Path('../index.html'),''),(Path('../../项目报告索引.html'),'v4/')]:
 h=p.read_text();tag='<p><a href="'+prefix+'V4.9论文实验报告'
 if tag in h and 'V4.10-12泛化与换行' not in h:p.write_text(h.replace(tag,'<p><a href="'+prefix+'V4.10-12泛化与换行/index.html">V4.10–12 泛化、增训与换行回放</a></p>'+tag,1))
