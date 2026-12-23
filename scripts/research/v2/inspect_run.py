from decisions import *
import sys
from PIL import Image
root=Path(sys.argv[1])
steps=records(root/'steps.jsonl')
frames=records(root/'frames.jsonl')
online=records(root/'online.jsonl')
dt=steps[0]['time']
assert not steps[-1]['contacts']
assert len(frames)==len(online)
for i,r in enumerate(online):
    assert r['input']==context(frames[:i+1],r['input']['instruction'])
    assert r['executed_ticks']<=4*round(.25/dt)
    for j,row in enumerate(steps[r['step']:r['end_step']]):
        assert np.allclose(row['command'],r['actions'][j//round(.25/dt)])
    for filename in r['input']['history'][-1]['images']:
        Image.open(root/filename).verify()
assert max(len(r['input']['history']) for r in online)==9
samples=build(root,online[0]['input']['instruction'],'scripted')
for r in samples:
    assert max(f['step'] for f in r['input']['history'])<r['label_start']
    assert r['label_end']<=len(steps)
    assert r['cloud_step']<=r['observation_step']
print(len(steps),len(frames),len(samples),len(list(root.glob('lidar*'))))
h="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V2.0 决策回放</title>
<style>body{margin:2% auto;max-width:1040px;padding:14px;background:#f6f6ef;color:#103e3c;font:16px/1.6 system-ui}article{display:grid;grid-template-columns:1fr 1fr;gap:10px}img{width:100%;display:block;border-radius:8px}section{padding:15px;background:white;border-radius:12px}button{padding:8px}input{width:75%}a{color:#006251}</style>
<h1>V2.0 · 四相机决策回放</h1>V8 A　/　脚本策略演示　/　等待 → 直行 4 秒 → 停车　/　不参与训练
<article></article><button>播放</button> <input type=range min=0 value=0><section></section>
<p>每次决策预测 4 个速度动作，每个持续 0.25 秒。新观测到达后打断剩余动作，重新决策。末帧无后续执行步。蓝本数据保留前视深度、四路 RGB、三维点云和底盘限幅后的指令。</p>
<a href="online.jsonl">在线决策</a>　<a href="decisions.jsonl">离线样本</a>　<a href="steps.jsonl">底盘执行</a>
<script>const data=DATA, slider=document.querySelector('input'),btn=document.querySelector('button');slider.max=data.length-1;
function show(){const r=data[+slider.value],h=r.input.history;
document.querySelector('article').innerHTML=h.at(-1).images.map((s,i)=>'<div>'+['前','左','右','后'][i]+'视<img src="'+s+'"></div>').join('');
document.querySelector('section').innerHTML='决策 '+r.id+' · 仿真 '+(r.step*DT).toFixed(2)+' 秒 · 已执行 '+r.executed_ticks+' 个物理步<br>历史时间步　'+h.map(f=>f.step).join(' / ')+'<br>速度序列 (m/s, rad/s)　'+r.actions.map(a=>'('+a.join(', ')+')').join(' → ')}
slider.oninput=show;let timer;btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='播放';return}if(slider.value===slider.max)slider.value=0;show();btn.textContent='暂停';timer=setInterval(()=>{slider.stepUp();show();if(slider.value===slider.max)btn.click()},500)};show()</script>"""
(root/'index.html').write_text(h.replace('DATA',json.dumps(online)).replace('DT',str(dt)).replace('蓝本数据','原始数据'))
