"""从同起点 JSON 生成独立的离线回放页。"""
from pathlib import Path
import numpy as np,json,csv,sys
out=Path(sys.argv[1])
base=Path(sys.argv[2])
rows=[]
replay={}
ms=[]
for i in range(1,61):
 uid='C%02d'%i
 for m,d in [(2,base),(3,out)]:
    a=json.loads((d/(uid+str(m)+'.json')).read_text())
    if m==2: old=a
    else:
        assert all(old[k]==a[k] for k in ['spawn','goal','line','skill','lane'])
    t=np.array(a['trace'])
    assert np.isfinite(t).all() and np.allclose(t[:,0],np.arange(len(t))/60)
    inside=(t[:,7]<=.30)&(abs(t[:,8])<=15)
    still=(abs(t[:,4])<=.05)&(abs(t[:,5])<=.08)
    ok=a['status']=='success'
    assert not ok or ((inside&still)[-61:].all() and a['peak']<=.01)
    rows.append(dict(id=uid,version=['V4','V4.5'][m-2],skill=a['skill'],reached=int(inside.any()),success=int(ok),reason=a['status'],final_cm=round(t[-1,7]*100,1),cross_cm=round(abs(t[-1,6])*100,1),yaw=round(t[-1,8],2),standstill=int(still[-61:].all()),contact=int(a['peak']>.01),seconds=round(t[-1,0],2)))
    if m==3:
        frames=[]
        for k,(j,_,pred) in enumerate(a['frames']):
            fn=f'{uid}3_{k:03d}.jpg'
            assert (out/fn).exists()
            frames.append([fn,*t[j,[0,4,5,7]].round(3).tolist(),round(pred['stop'],3) if pred else None])
            if pred:ms.append(pred['ms'])
        replay[uid]=frames
with (out/'paired.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def score(data):
 return [sum(r[k] for r in data) for k in ('reached','success','standstill','contact')]
table=''
for skill,label in [('all','全部'),('straight','直行'),('lat','横向纠偏'),('yaw','偏航恢复'),('combo','组合偏差'),('entry','斜向入行'),('turn','大角度转入')]:
 pair=[r for r in rows if skill=='all' or r['skill']==skill]
 n=len(pair)//2
 a,b=[score(pair[j::2]) for j in range(2)]
 print(skill,n,a,b)
 if skill=='all':total=b
 table+=f'<tr><td>{label}</td><td>{n}</td><td>{a[0]} → {b[0]}</td><td>{a[1]} → {b[1]}</td><td><meter min="0" max="{n}" value="{b[1]}"></meter> {100*b[1]/n:.0f}%</td></tr>'
bad=[r for r in rows[1::2] if not r['success']]
print('failed',bad)
options=''.join(f'<option value="{r["id"]}">{r["id"]} · {r["skill"]} · {r["reason"]} · {r["final_cm"]} cm</option>' for r in rows[1::2])
detail=''.join(f'<tr><td>{r["id"]}</td><td>{r["reason"]}</td><td>{r["final_cm"]}</td><td>{r["cross_cm"]}</td><td>{r["yaw"]}</td></tr>' for r in bad)
page=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V4.5 局部驾驶验收</title>
<style>body{{background:#f2f5ef;color:#193a34;font:16px/1.7 system-ui;margin:4% auto;width:min(94%,960px)}}section{{padding:2% 4%;background:white;border-radius:14px;margin:18px 0;overflow:auto}}h1{{line-height:1.25}}strong,a{{color:#086951}}meter{{accent-color:#086951;width:65%}}td,th{{padding:7px;text-align:left;border-bottom:1px solid #eee}}table{{width:100%;white-space:nowrap}}img{{width:min(100%,640px);display:block;margin:12px auto}}select,button{{font:inherit;padding:5px}}input{{width:90%}}small{{color:#42615b}}</style>
<small>ISAAC SIM　/　C 布局　/　60 组配对　/　2026.12.22</small>
<h1>V4.5 局部驾驶 · 严格停稳 {total[1]}/60</h1>
<p>本轮提供了目标位移长度，验证的是带里程计进度的定距驾驶。仅凭自由语言选路或识别行尾停车仍未通过验收。</p>
<section><h2>V4 均衡组 → V4.5 联合版</h2><table><tr><th>任务</th><th>回合</th><th>到达</th><th>严格停稳</th><th>新版成功率</th></tr>{table}</table>
<p>到达要求距离 ≤ 30 cm 且朝向误差 ≤ 15°。严格停稳还要求连续 1 秒 |v| ≤ 0.05 m/s、|ω| ≤ 0.08 rad/s，且无碰撞。新版末段静止 {total[2]}/60，接触 {total[3]}/60。首轮复位超限任务按原容差补测，服务重启时的 C01 已隔离重跑。</p>
<p>前版用固定终点图，新版用起点至终点的直线长度减去已走出的净位移，角度变化取自仿真里程计。没有逐步提供目标坐标或专家接管。总差异包含输入条件、训练结构和控制改动。C 已重复使用，属于回归测试。</p></section>
<section><h2>逐回合前视回放</h2><select id="pick">{options}</select> <button id="play">播放 / 暂停</button><img id="frame" alt="仿真车辆前视"><input id="bar" type="range" min="0" value="0"><p id="numbers"></p>
<h3>未通过回合</h3><table><tr><th>编号</th><th>终止</th><th>终距 cm</th><th>轨迹偏差 cm</th><th>终姿误差 °</th></tr>{detail}</table></section>
<section><h2>语言能否决定方向？</h2><p>训练共 145 回合、5,179 帧。沿行 88、入行 31、左转 14、右转 12，只有 4 条固定英文句子。闭环按任务选取固定文本特征。换句测试另行编码，不参与训练。</p>
<p>固定 B 的 36 张首帧，交换左右指令，训练句式仅 1/36 同时符合左正、右负。两组新英文和两组新中文合计 0/144。起步时可能应先直行，这项敏感性检查无法代替真正的分岔路选择。需要同一起点多种可行任务的配对采集。</p>
<p>当前速度、停车和静止判断分支只读运动状态与位移进度。现有示范均要求定点停车，无法验证“继续通过”和“在此停车”的语言差异。上层不能据此把静止当作任务完成。</p></section>
<section><h2>复核与复现</h2><p>冻结 OmniVLA 视觉与语言编码器，新训练融合层与动作头。当前前左右三图、0.5/1 秒前的前视图、速度、角速度和相对偏航。车体轨迹与未来速度作辅助监督，执行直接使用速度、角速度和停车概率。独立雷达保护。B 36 回合 1,250 帧，4,000 步中选第 3,700 步，停车判断错 3 帧。仿真暂停推理，服务内部中位耗时 {np.median(ms):.1f} ms，P95 {np.percentile(ms,95):.1f} ms，不含图像传输。</p>
<a href="paired.csv">配对结果</a> · <a href="manifest.jsonl">训练清单</a> · <a href="train.log">训练日志</a> · <a href="probe.json">换指令</a> · <a href="unseen.json">新句式</a> · <a href="code.zip">代码</a></section>
<script>const data={json.dumps(replay)};</script>"""
page+="""
<script>
const el=id=>document.getElementById(id),pick=el('pick'),bar=el('bar');let timer;
function draw(){const [file,t,v,w,d,s]=data[pick.value][+bar.value];el('frame').src=file;el('numbers').textContent=t+' 秒　实速 '+v+' m/s　角速度 '+w+' rad/s　终点距离 '+d+' m　停车概率 '+(s??'结束')}
pick.onchange=()=>{clearInterval(timer);timer=null;bar.value=0;bar.max=data[pick.value].length-1;draw()};bar.oninput=draw;
el('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;return}timer=setInterval(()=>{bar.value=(+bar.value+1)%(+bar.max+1);draw()},250)};pick.onchange()
</script></html>"""
(out/'index.html').write_text(page)
