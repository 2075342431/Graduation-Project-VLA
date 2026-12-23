"""从离线清单与代表回放重建报告。"""
import json,sys,statistics,csv
from pathlib import Path
p=Path(sys.argv[1])
def read(n):return json.loads((p/n).read_text())
s=read('summary.json')
E=read('episodes.json')
C=read('cases.json')
P=read('pilot.ok')
S=list(csv.DictReader((p/'samples.csv').open(encoding='utf-8-sig')))
T={'straight':'双向沿行','lat':'横偏恢复','yaw':'偏航恢复','combo':'组合偏差','entry':'斜向入行','turn':'地头转入'}
status={'succeeded':'停稳','contact':'物理接触','reset':'复位超限','timeout':'超时','distance':'距离超限','heading':'朝向超限','moving':'未停稳'}
def bar(name,d):
    n=sum(d.values())
    return '<div class="row"><strong>'+name+'</strong><div class="bar">'+''.join(f'<span class="{k}" style="width:{100*d.get(k,0)/n:.4f}%">{d.get(k,0)}</span>' for k in 'LSR')+'</div></div>'
def tr(*v):return '<tr>'+''.join(f'<td>{x}</td>' for x in v)+'</tr>'
def select(g):return [e for e in E if g(e)]
def pct(a,b):return f'{100*a/b:.2f}%'
def skill(k):
    z=select(lambda e:e['skill']==k)
    def tally(l):
        a=[e for e in z if e['id'][0]==l]
        return f"{sum(e['success'] for e in a)} / {len(a)}"
    return tr(T[k],tally('A'),tally('B'),*[sum(e[x] for e in z) for x in ['L','S','R','full','balanced']])
def name(u):
    e=next(e for e in E if e['id']==u)
    return f"{u}　{T[e['skill']]} · {status[e['status']]}　{e['lane'][-2:]} 行向"+('北' if e['heading']=='N' else '南')
a,b=s['train'],s['val']
good=select(lambda e:e['success'])
turns=[e for e in good if e['skill']=='turn']
fail=[e for e in E if not e['success']]
nb=s['balanced']//3
sensor=s['frames']
verified=[e for e in E if e['full']]
raw_counts='、'.join(f"{status[k]} {x}" for k,x in s['status'].items())
pilot=''.join(tr(r['id'],*[f"{r[k]*m:+.1f}" for k,m in [('cte',100),('yaw',57.296),('w',57.296),('y',100),('cte_end',100)]]) for r in P)
tables=''.join(tr(e['id'],T[e['skill']],status[e['status']],f"{e['start_err']*100:.1f}",f"{e['err']:.2f}",f"{e['peak_N']:.2f}",f"{e['box_min']:.2f}",e['windows'],e['full']) for e in fail)
data={u:dict(**z,ep=next(e for e in E if e['id']==u)) for u,z in C.items()}
sides=[sum(e['rotation_deg']*sign>70 for e in turns) for sign in (1,-1)]
body=f"""
<header><small>农业导航　／　V4　　2026.12.21　　ISAAC SIM 6.0.1　·　训练冻结</small>
<h1>果园专家示范采集与质量评估</h1>
<p>200 次独立实跑，{len(good)} 次完成停车。经逐窗检查和去重，A 留下 <b>{a['keep']:,}</b> 个训练窗口，B 留下 <b>{b['keep']:,}</b> 个验证窗口。适合开展局部路径跟踪和纠偏实验。闭环右偏是否改善，仍须在冻结的 C 上另做模型评测。</p>
<nav><a href="#drive">看回放</a><a href="#action">看动作分布</a><a href="#qa">核查质量</a><a href="#files">下载清单</a></nav></header>
<div class="cards">{''.join(f'<article><small>{label}</small><h2>{value}</h2>{text}</article>' for label,value,text in [('有效停车',f'{len(good)} / 200',f"{len(fail)} 次未通过"),('四机同步时刻',f'{sensor:,}',f"{sum(s['cameras']):,} 张有效图"),('可加载窗口',f"{s['loaded']:,}",'当前图与目标图配对'),('均衡训练子集',f"{s['balanced']:,}",f'左、直、右各 {nb} 个')])}</div>
<section id="drive"><h2>驾驶回放</h2>
<select aria-label="回合" id="case">{''.join(f'<option value="{u}">{name(u)}</option>' for u in C)}</select>
<div class="view"><div class="imgs"><img id="clip" alt="前、左、右、后四相机实录"><span>前</span><span>左</span><span>右</span><span>后</span></div><canvas width="500" height="500" id="map"></canvas></div>
<div class="ctrl"><button id="play">播放</button><input type="range" id="time" aria-label="帧序号" min="0" value="0"><output id="clock"></output></div>
<p id="tele"></p><p id="note"></p><small>图像每 0.5 秒更新。俯视图上北下南，虚线为参考路线，绿线为实测轨迹，箭头为车头。近障距离取水平雷达最小值。接触力取整回合峰值。</small>
</section>
<section id="action"><h2>左、直、右的有效动作分布</h2>
<p>坐标系以车头为前方，左为正。按第 8 个未来路点的横移分组，<b class="left">左移 &gt; 5 cm</b>，灰色为 ±5 cm 以内，<b class="right">右移 &gt; 5 cm</b>。</p>
{bar('A 原始',a['raw'])}{bar('A 通过',a['directions'])}{bar('A 均衡',dict.fromkeys('LSR',nb))}{bar('B 原始',b['raw'])}{bar('B 通过',b['directions'])}
<p>均衡子集覆盖 {s['balanced_episodes']} 个 A 回合。按实测横移在每个方向内轮流从不同回合无放回取样，固定随机种子 20261221。B 保持筛选后的自然分布。子集已包含在 A 中，未做镜像或补帧。</p>
<div class="scroll"><table><thead>{tr('技能','A 成功 / 尝试','B 成功 / 尝试','左','直','右','合格窗','入选均衡')}</thead>{''.join(skill(k) for k in T)}</table></div>
<p>成功回合向北 {sum(e['heading']=='N' for e in good)} 次、向南 {sum(e['heading']=='S' for e in good)} 次。地头转入中，实测转角超过 70° 的左转 {sides[0]} 次、右转 {sides[1]} 次。横偏通过向前转向恢复。斜入采用 20°～42° 的计划夹角。长度包含局部路段与 24 米整行，实际累计 {sum(e['meters'] for e in E):.1f} 米。</p>
<p>当前专家使用真值位姿、中心线和预设终点。采集范围限于 V8 果园 A、B 的 01～04 行与相邻地头，05 行未作为任务通道，C 未采集。未覆盖完整掉头换行、纯横向蟹行、动态避障、语言选目标或实车。侧视画面可能看到相邻留出行。</p></section>
<section id="qa"><h2>从原始记录到可用样本</h2>
<p>{raw_counts}。{len(verified)} 个回合有合格窗口，{s['groups'].get('recovery',0)} 个仅保留纠偏段，{s['groups'].get('reject',0)} 个隔离。共 {s['windows']:,} 个候选窗口，保留 {s['pool']['full']:,} 个，另有 {s['pool'].get('recovery',0)} 个纠偏窗口。相邻窗口重叠，不能视为独立场景数。</p>
<h3>传感器和物理状态</h3>
<div class="scroll"><table>{''.join(tr(k,f'{n:,} / {sensor:,}',pct(n,sensor)) for k,n in zip(['前视','左视','右视','后视'],s['cameras']))}</table></div>
<p>每回合均通过 v4.episode.v1 校验。四路 640 × 360 图像逐帧解码，检查掩码、尺寸与像素标准差 &gt; 3。里程计、命令与接触力按 60 Hz 保存，四机和 16 线 PhysX 雷达按 2 Hz 在同一仿真步读取，写入时间最大差 {max(e['max_skew'] for e in E)*1e6:.4f} 微秒。每次发射 2,160 条射线，最少 {min(e['min_hits'] for e in E)} 条有效回波，0° 环与水平扫描逐点一致。同一步时间戳无法独立排除渲染管线延迟。</p>
<p>复位容差 6 cm、0.06 rad，速度和角速度上限 0.05 m/s、0.08 rad/s。成功要求末 1 秒位置误差 ≤ 30 cm、朝向误差 ≤ 15°，速度与角速度均在限内，且监测对象接触力分量峰值 ≤ 0.01 N。成功停车误差中位数 {statistics.median(e['err'] for e in good)*100:.1f} cm。</p>
<h3>失败复查</h3><p>A001～A048 使用 109 个登记障碍物，A049 起扩为 176 个，B 为 169 个。全量补查 60 Hz 车体中心到非地面低位碰撞盒的平面距离，低于 45 cm 标记风险。A026 在条纹柱前受阻，原监测未覆盖该柱，前视低信息帧被隔离。A138 和 B026 的扩展监测记录了接触。几何距离只作风险筛查。</p>
<details><summary>展开 {len(fail)} 次失败记录</summary><div class="scroll"><table><thead>{tr('编号','技能','状态','复位 cm','终距 m','峰值 N','距盒 m','候选','合格')}</thead>{tables}</table></div></details>
<h3>标签与样本可加载性</h3>
<p>每窗取 4 秒后的目标图和 8 个间隔 0.4 秒的实测路点，位置按 0.1 米一格，朝向以相对角余弦和正弦保存。独立旋转里程计位移复核，最大位置误差 {s['scale_max']:.2g} 米，朝向分量误差 {s['yaw_max']:.2g}。合格窗峰值坐标的 P95 为 {s['p95grid']:.2f} 格，最大 {s['max_grid']:.2f} 格。按指令积分与实测末点横移反号且均超过 5 cm 剔除，单独因此排除 {s['reasons'].get('opposite',0)} 个窗口。</p>
<p>全部候选都执行 NPZ 导出、契约读回、八张图字节校验及 V4 训练入口的双前视图读取，{s['loaded']:,} / {s['windows']:,} 通过。实际适配器消费当前和目标前视图。有效窗口中 {a['near_stop']+b['near_stop']} 个末路点速度低于 0.05 m/s，尾段受 4 秒目标图约束，缺少持续静止监督。未运行模型前向、训练或 C 闭环。</p>
<details><summary>12 回合对称试采和坐标核对</summary><p>横偏、偏航、组合各 4 次，首个动作窗左、右各 6 次。表内正号表示左侧或逆时针。</p><div class="scroll"><table><thead>{tr('回合','初始横偏 cm','初始偏航 °','首指令 °/s','3.2 秒横移 cm','末横偏 cm')}</thead>{pilot}</table></div></details>
<h3>去重与训练验证隔离</h3>
<p>前视 JPEG 完全重复 {s['front_repeats']} 帧，四路同时重复 {s['four_repeats']} 组。把前视缩成 32 × 18 灰度图，以像素均方根差 ≤ 8 / 255 筛查，{s['near']} 帧与较早帧相近，占 {pct(s['near'],sensor)}，包括停车静止帧。集内按当前图贪心去重，移除 {s['reasons'].get('repeat',0)} 个窗口。</p>
<p>跨集路径、轨迹 ID 和布局 ID 重叠均为 0。前视相同哈希 {s['cross_exact']} 个，四机相同哈希 {s['cross_four']} 个。B 有 {s['cross']} 帧与 A 相近，当前图或目标图命中即排除，共排除 {s['reasons'].get('layout_near',0)} 个窗口。A、B 共享部分行道几何与物件，阈值筛查仍可能漏掉视觉相似性。B 只支持同类果园跨布局评估。</p></section>
<section id="files"><h2>数据与复现</h2><p>act · isaac-sim-601 容器内目录</p><code>{s['root']}</code>
<p>episodes/ 保存 HDF5。result/train 和 result/val 为合格 NPZ，result/balanced 为均衡训练子集，result/recovery 单列可用纠偏段。raw_npz 包含隔离窗口。pending 中的工程试跑未计入正式回合。</p>
<nav>{''.join(f'<a href="{fn}">{label}</a>' for fn,label in [('episodes.csv','逐回合清单'),('frames.csv','逐帧核验'),('samples.csv','逐窗口核验'),('balanced.csv','均衡子集'),('summary.json','统计摘要'),('A.json','A 计划'),('B.json','B 计划'),('code/README.md','复现说明'),('code.zip','脚本包')])}</nav></section>
"""
(p/'index.html').write_text((Path(__file__).with_name('page.html')).read_text().replace('BODY_HERE',body).replace('DATA_HERE',json.dumps(data,ensure_ascii=False)))
