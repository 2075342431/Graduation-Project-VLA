"""运行 python3 experiments/v5/report.py <下载后的实验目录>。"""
import ast
import csv
import json
import math
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from PIL import Image

root = Path(sys.argv[1]).resolve()
groups = ['frame','gru','proprio']
names = ['逐帧重置','递推记忆','运动诊断']
labels = dict(success='成功',timeout='超时',boundary='越界',miss='停车位置或角度不符',
              collision='碰撞',contact='接触',lidar='雷达保护')
tasks = {}
rows = []
for g, name in zip(groups,names):
    folder = root/g
    files = sorted(folder.glob('D??3.json')) + sorted(folder.glob('Ds??.npz'))
    assert len(files)==20
    phrases = next(ast.literal_eval(n.value) for n in ast.parse((folder/'phrases.py').read_text()).body
                   if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='test')
    for file in files:
        short = file.suffix=='.npz'
        prefix = file.stem
        if short:
            i,k = map(int,prefix[2:])
            uid, skill, phrase = prefix,['左转','右转','直行 1.5 米','立即停车'][k],phrases[i][k]
            with np.load(file) as d:
                result = str(d['status'])
                trace = d['track']
                times = []
                for j, rgb in enumerate(d['frames'][:,0]):
                    Image.fromarray(rgb).save(folder/f'{prefix}_{j:03}.jpg',quality=90)
                    times.append(j*30)
        else:
            d = json.loads(file.read_text())
            uid,skill,phrase = d['id'],d['skill'],d['instruction']
            result = d['status']
            trace = np.array(d['trace'])
            times = [x[0] for x in d['frames']]
        assert len(times)>0 and np.isfinite(trace).all()
        for j in range(len(times)):
            with Image.open(folder/f'{prefix}_{j:03}.jpg') as im:
                im.load()
        track = [[round(t/60,2),round(trace[t,4],3),round(trace[t,5],3),
                  round(trace[t,6 if short else 7],2)] for t in times]
        dist = math.dist(trace[0,1:3],trace[-1,1:3])
        left = None if short else round(trace[-1,7],3)
        task = tasks.setdefault(uid,dict(skill=skill,phrase=phrase,short=short,runs=[]))
        assert (skill,phrase)==(task['skill'],task['phrase'])
        task['runs'].append(dict(path=f'{g}/{prefix}_',status=labels[result],values=track))
        rows.append([g,uid,skill,phrase,result,round((len(trace)-1)/60,3),round(dist,3),left,len(times),str(file.relative_to(root))])
assert len(tasks)==20 and all(len(x['runs'])==3 for x in tasks.values())
with (root/'episodes.csv').open('w',encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['组别','任务','技能','指令','结果','时长_s','起终净位移_m','距目标_m','回放帧数','原记录'])
    writer.writerows(rows)
metrics=json.loads((root/'metrics.json').read_text())
table=''
for g,name in zip(groups,names):
    a,b=[Counter(x[4] for x in rows if x[0]==g and x[1].startswith('Ds')==flag) for flag in [False,True]]
    failures=' · '.join(f'{labels[k]} {v}' for k,v in (a+b).items() if k!='success')
    n=a['success']+b['success']
    table+=f'<tr><td>{name}</td><td>{a["success"]}/12</td><td>{b["success"]}/8</td><td>{n}/20　<meter value="{n}" max="20"></meter></td><td>{failures}</td></tr>'
offline=''
for g,name in zip(groups,names):
    if g in metrics:
        m=metrics[g]
        offline+=f'<tr><td>{name}</td><td>{math.degrees(m["yaw"]):.2f}°</td><td>{m["progress"]:.3f} m</td><td>{m["speed"]:.3f} m/s</td><td>{m["stop_error"]:.2%}</td></tr>'
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V5.0 · 无地图时序记忆</title>
<style>
body{margin:auto;padding:4vw;max-width:1130px;background:#f5f5ed;color:#173b38;font:16px/1.75 system-ui}
header,section{padding:2.4vw;border-radius:16px;margin-bottom:20px;background:white;overflow:auto}
header{background:#103f3b;color:#fbfff8} small{letter-spacing:2px;color:#abe0c5}h1,h2,h3,p{margin:.4em 0}
a{color:#126758}table{width:100%;text-align:left;border-collapse:collapse;white-space:nowrap}td,th{padding:10px;border-bottom:1px solid #dfebe5}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px} img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#102824}
button,select{font:inherit;padding:5px 12px;border-radius:8px;color:white;background:#116655;border:none}input{width:100%;accent-color:#14765e}
b{color:#a44723}output{font-size:14px;font-variant-numeric:tabular-nums} @media(max-width:680px){.grid{grid-template-columns:1fr}section,header{padding:16px}h1{font-size:26px}}
</style>
<header><small>农业导航　/　ISAAC SIM　/　2026.12.23</small><h1>V5.0　无地图时序记忆</h1>
<p>递推记忆降低了相对航向误差。闭环驾驶中，三组均未完成农业任务。加入高频运动估计和技能长度先验后，诊断组完成全部 8 项短动作。</p></header>
<section><h2>01　相同任务的闭环对照</h2><p>D 布局固定子集，每组 20 项。共 60 次运行，共用 20 个任务。D 已用于历史评估。</p>
<table><tr><th>实验条件</th><th>农业</th><th>短动作</th><th>总成功数</th><th>失败原因</th></tr>@TABLE</table>
<p>逐帧组保留两帧前视历史，每次重置 GRU。递推组在回合内延续隐藏状态。运动诊断组还使用 60 Hz 车体速度窗、训练集典型技能距离和原速度头，无法单独归因于记忆。</p></section>
<section><h2>02　同步前视回放</h2><select id="task"></select> <button id="play">播放</button> <span id="clock"></span>
<p id="phrase"></p><div class="grid" id="grid"></div><input type="range" id="slider" min="0" value="0" aria-label="时间">
<p>每格显示最终结果。画面约每 0.5 秒采样一次，较短回合结束后定格。农业显示距目标的直线距离，短动作显示距起点的净位移。距离只供评分和回看。</p></section>
<section><h2>03　离线验证与闭环差距</h2>
<table><tr><th>B 验证集</th><th>航向 MAE</th><th>进度 MAE</th><th>速度 MAE</th><th>停车分类错误率</th></tr>@OFFLINE</table>
<p>A 训练 256 回合、6,601 帧，B 验证 64 回合、1,755 帧。每组训练 900 步，批量 32。离线使用上一帧专家动作，闭环使用模型自己下发的动作。停车分类以专家速度低于 0.001 m/s 为标签，不能代表车辆在目标处停稳。</p>
<h3>为何会提前停车</h3><p>D01 要求沿行行驶 5.6 米，指令只说在指定点停车。模型没有收到目标位置或可辨认的终点标志。运动诊断组按训练集跟行典型距离 3.03 米估算终点，容易过早制动。转弯还需单独检查轨迹与角度。</p>
<p>下一次用同起点、不同语言距离或地标的成对任务，检验改变目标能否改变停车点。保留同样的输入限制。</p></section>
<section><h2>04　模型与评分边界</h2><p>三视角视频、八类语言意图、速度与上一动作 → 128 维 GRU → 技能修正、局部运动估计和制动 → 冻结的 V4.11 驾驶头与动作解码 → 独立保护与底盘。</p>
<p>当前记忆在回合开始时重置。长期语义记忆、探索与跨技能调度尚待训练。推理不读显式地图、拓扑图、地点检索结果或真值剩余距离。</p>
<details><summary>评分规则和实验记录</summary><p>农业任务需距终点 ≤ 0.30 m、航向误差 ≤ 15°、线速度绝对值 ≤ 0.05 m/s、角速度绝对值 ≤ 0.08 rad/s，连续 61 个物理步达标。横向误差超过 1.25 m 判越界，38 秒超时。短动作最长 12 秒，连续 65 步停稳后检查角度及位移。前方雷达小于 0.35 m 触发独立保护。</p></details>
<a href="episodes.csv">逐回合 CSV</a>　<a href="metrics.json">离线指标</a>　<a href="motion.log">运动诊断</a>　<a href="run.log">训练记录</a>　<a href="../index.html">V5 索引</a></section>
<script>
const data=@DATA, get=id=>document.getElementById(id), sel=get('task'), slider=get('slider'), btn=get('play');
let timer, item;
for(const [id,d] of Object.entries(data))sel.add(new Option(id+' · '+d.skill,id));
function draw(){
 const t=+slider.value/2;
 get('clock').textContent=t.toFixed(1)+' s';
 item.runs.forEach((r,i)=>{
 let j=Math.min(+slider.value,r.values.length-1),[s,v,w,d]=r.values[j];
 get('im'+i).src=r.path+String(j).padStart(3,'0')+'.jpg';
 get('val'+i).textContent=s+' s　'+v+' m/s　'+w+' rad/s　'+(item.short?'净位移 ':'距目标 ')+d+' m';
 });
}
function stop(){clearInterval(timer);timer=null;btn.textContent='播放'}
function choose(){
 stop();item=data[sel.value];slider.value=0;slider.max=Math.max(...item.runs.map(r=>r.values.length))-1;
 get('phrase').textContent=item.phrase;
 get('grid').innerHTML=item.runs.map((r,i)=>'<div><h3>'+['逐帧重置','递推记忆','运动诊断'][i]+' · <b>'+r.status+'</b></h3><img id="im'+i+'"><output id="val'+i+'"></output></div>').join('');draw()
}
btn.onclick=()=>{if(timer)return stop();if(slider.value===slider.max)slider.value=0;draw();btn.textContent='暂停';timer=setInterval(()=>{slider.stepUp();draw();if(slider.value===slider.max)stop()},500)};
sel.onchange=choose;slider.oninput=draw;choose()
</script></html>"""
(root/'index.html').write_text(page.replace('@TABLE',table).replace('@OFFLINE',offline).replace('@DATA',json.dumps(tasks,ensure_ascii=False).replace('</','<\\/')))
print(len(rows),sum(r[-2] for r in rows))
