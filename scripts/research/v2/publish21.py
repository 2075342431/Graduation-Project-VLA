from pathlib import Path
import csv,json,collections,sys
p=Path.home()/'桌面/nav-vla/回放/V2.1专家采集'
rows=json.loads((p/'stats.json').read_bytes())
names={'entry':'入行','exit':'出行','recover':'偏航回正','follow':'沿行'}
for r in rows:r['skill']=names[r['mode']]
ok=[r for r in rows if r['status']=='success']
print(len(rows),len(ok),sum(r['samples'] for r in rows),sum(r['frames'] for r in rows),sum(r['clouds'] for r in rows))
with (p/'逐例统计.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,[k for k in rows[0] if k!='path'],extrasaction='ignore')
 w.writeheader();w.writerows(rows)
h="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V2.1 专家采集</title><style>body{font:16px/1.7 system-ui;max-width:1020px;margin:auto;padding:18px;background:#f6f7ef;color:#113633}section{padding:16px;background:white;border-radius:14px}select,button{font:inherit;padding:6px;max-width:100%}td,th{text-align:left;padding:5px;border-bottom:1px solid #ddd}table{width:100%}img{width:100%}input{width:70%}a{color:#076554}</style>
<a href="../../项目报告索引.html">项目索引</a>　/　V8 · A 与 B　/　<a href="逐例统计.csv">逐例统计 CSV</a>
<h1>V2.1　四相机几何专家示范</h1>"""
h+=f"<section>完成 {len(rows)} / 200 回合　合格 {len(ok)}　隔离 {len(rows)-len(ok)}　决策样本 {sum(r['samples'] for r in rows):,}<br>四路 RGB 共 {4*sum(r['frames'] for r in rows):,} 张　前视深度 {sum(r['frames'] for r in rows):,} 帧　点云 {sum(r['clouds'] for r in rows):,} 帧</section>"
h+='<table><tr><th>场景 / 技能</th><th>合格 / 完成</th><th>样本</th><th>失败</th></tr>'
for l in 'AB':
 for m in names:
    group=[r for r in rows if r['layout']==l and r['mode']==m]
    fail=collections.Counter(r['status'] for r in group if r['status']!='success')
    h+=f"<tr><td>{l} · {names[m]}</td><td>{len(group)-sum(fail.values())} / {len(group)}</td><td>{sum(r['samples'] for r in group)}</td><td>{dict(fail) or '—'}</td></tr>"
h+='''</table><p>同一 V8 场景库的 Orchard_A 与 Orchard_B，五行中心线相同。按行、正反方向和技能分层生成局部目标，起点横偏和航向扰动随机化。回正任务为人工构造偏差，非 VLA 实际失败重标。专家使用仿真位姿闭环控制，目标向量由仿真位姿计算。未测陌生布局泛化。</p>
<section><select></select><p id="desc"></p>左上前视 · 右上后视 · 左下左视 · 右下右视<img><button>播放</button> <input type=range min=0><div id="read"></div></section>
<p>控制验收要求无记录接触，距离小于 0.32 米、横偏小于 0.17 米、航向误差小于 12°，低速稳定 1 秒。只导出合格回合的动作段。预览按每秒 2 组采样，速度为底盘限幅指令。</p>
<script>const rows=DATA,sel=document.querySelector('select'),bar=document.querySelector('input'),b=document.querySelector('button');
let timer;
rows.forEach((r,i)=>sel.add(new Option(r.id+' · '+r.skill+' · '+r.status,i)));
function show(){let r=rows[sel.value],a=r.path[bar.value];document.querySelector('img').src='preview/'+r.id+'/'+bar.value+'.jpg';document.querySelector('#read').textContent=a[0]+' s　位置 '+a.slice(1,3).map(x=>x.toFixed(2))+' m　线速度 '+a[3].toFixed(2)+' m/s　角速度 '+a[4].toFixed(2)+' rad/s'}
sel.onchange=()=>{let r=rows[sel.value];bar.max=r.path.length-1;bar.value=0;document.querySelector('#desc').textContent=r.instruction+'　初始横偏 '+r.offset.toFixed(2)+' m　航向偏差 '+r.angle.toFixed(1)+'°';show()};bar.oninput=show;b.onclick=()=>{if(timer){clearInterval(timer);timer=null;b.textContent='播放';return}if(bar.value===bar.max)bar.value=0;b.textContent='暂停';timer=setInterval(()=>{bar.stepUp();show();if(bar.value===bar.max)b.click()},500)};sel.onchange()</script>'''.replace('DATA',json.dumps(rows,ensure_ascii=False))
(p/'new.html').write_text(h);(p/'new.html').replace(p/'index.html')
idx=p.parents[1]/'项目报告索引.html';s=idx.read_text()
if 'V2.1专家采集/index.html' not in s:idx.write_text(s.replace('<main>','<main><p><a href="回放/V2.1专家采集/index.html">V2.1 · A/B 专家采集统计与四路回放</a></p>',1))
