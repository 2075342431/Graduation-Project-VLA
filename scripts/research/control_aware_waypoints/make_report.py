from html import escape
import json
from pathlib import Path
import statistics
import sys


p = Path(sys.argv[1])
def load(name):
    return json.loads((p/name).read_text())
def table(headers, lines):
    def cells(row, tag):
        return "".join(f"<{tag}>{escape(str(s))}</{tag}>" for s in row)
    return '<div class="scroll"><table><thead><tr>' + cells(headers, "th") + "</tr></thead><tbody>" + "".join(
        f'<tr>{cells(row, "td")}</tr>' for row in lines) + "</tbody></table></div>"
def yes(value):
    return "是" if value else "否"
def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"

r = load("results.json")
g = load("t1_geometry.json")
m = load("t1_geometry_modalities.json")
s = load("t3_same_observations.json")
assert len(r["T1"])==6 and len(r["T3"])==13
labels = {"recheck":"旧右起点复测", "regression":"历史回归", "unseen_start":"未见起点", "unseen_layout":"未见布局",
          "physx_contact":"PhysX 接触", "lidar_safety_stop":"激光安全停车", "safety_scan":"激光安全停车",
          "model_stop":"模型锁停", "timeout":"超时", "sensor_timeout":"传感器超时"}
t1 = table(("任务","用例","组","推进 m","最大 |CTE| m","最终距目标 m","进 0.30 m 目标区","提前锁停","结束","标准通过"),
    ((a["case"],labels[a["split"]],a["arm"],fmt(a["farthest_advance_m"]),fmt(a["cte_max_abs_m"]),
      fmt(a["final_distance_m"]),yes(a["approach_by_project_0p30"]),yes(a["lock_before_entry"]),
      labels.get(a["termination"],a["termination"]),yes(a["project_success"])) for a in r["T1"]))
t3 = table(("用例","任务","组","正确区到达","区内静止 s","提前锁停","到达后出区","错目标停靠","树干接触","结果"),
    ((labels[a["split"]],a["task"],a["arm"],yes(a["goal_entered"]),fmt(a["in_zone_still_final_s"]),
      yes(a["early_lock"]),yes(a["left_zone_after_entry"]),yes(a["wrong_goal_stop"]),a["tree_contacts"],
      labels.get(a["termination"],a["termination"])) for a in r["T3"]))
selection = table(("任务","布局 / 回合","组","选点序号 P50","时域 P50 s","弧长 P05 / P50 m","序号 > 4"),
    ((task, a.get("case",a.get("task")),a["arm"],fmt(a["selection"]["index_p05_p50_p95"][1]),
        fmt(a["selection"]["time_p05_p50_p95_s"][1])," / ".join(fmt(v) for v in a["selection"]["arc_p05_p50_p95_m"][:2]),
        f'{a["selection"]["fraction_after_wp4"]:.0%}') for task in ("T1","T3") for a in r[task]))
train_t1 = r["training"]["T1"]["matched"]
train_t3 = r["training"]["T3"][0]["shared"]
audit = []
for band, values in s["bands"].items():
    for arm in ("Aplus","Bmatched","Near","Cmatched","Dmatched"):
        counts = tuple(values[f"{arm}_{seed}"]["p_ge_threshold"] for seed in range(3))
        medians = tuple(values[f"{arm}_{seed}"]["p_median"] for seed in range(3))
        audit.append((band,values["n"],arm," / ".join(map(str,counts))," / ".join(fmt(v,4) for v in medians)))
audit_t3 = table(("距目标 m","帧数","组","p ≥ 0.5 帧数（seed 0/1/2）","Stop 概率中位数（seed 0/1/2）"), audit)
d = r["training"]["T3"][0]["sampling"]
sampling = table(("组（seed 0）","原始正","原始负","动态正","动态负","困难继续"),
    ((k,v["original"]["positive"],v["original"]["negative"],v["dynamic"]["positive"],v["dynamic"]["negative"],v["hard"]["negative"])
     for k,v in d.items()))
probe = table(("组","验证集近段横向 MAE m","远段横向 MAE m","ADE m","FDE m","换 RGB 后选点横向位移 m","换扫描后选点横向位移 m"),
    ((arm,fmt(sum(a["abs_dy_m"][:4])/4,4),fmt(sum(a["abs_dy_m"][4:])/6,4),fmt(a["ADE"],4),fmt(a["FDE"],4),
      fmt(a["swap"]["image"]["median_abs_change_track_y_m"],4),
      fmt(a["swap"]["scan"]["median_abs_change_track_y_m"],4)) for arm,a in m["models"].items()))
first = g["runs"]["lane03_empty"]["first_opposite_track"]
fit_cases = []
prior = Path("data/qa/lawanle_interventions_uBvmYvwT")
for arm, folder, fname in (("Aplus",prior,"Aplus"), ("Bmatched",prior,"Bmatched"),
                           ("Near",p,"T3_near"), ("Cmatched",p,"Cmatched"), ("Dmatched",p,"Dmatched")):
    for v in json.loads((folder/f"fit_{fname}.json").read_text())["results"]["language"]:
        h = [z for z in v["directions"] if z["set"].startswith("heldout_episode")]
        pair_gaps = [z["late_y_m"][0]-z["late_y_m"][1] for z in h]
        stop = [z for z in v["stop"] if z["set"].startswith("heldout_episode")]
        pos = [z for z in stop if z["target"]==1]
        neg = [z for z in stop if z["target"]==0]
        fit_cases.append((arm,v["seed"],f"{sum(gap>0 for gap in pair_gaps)}/{len(h)}",
                          fmt(statistics.median(pair_gaps),4),
                          f"{sum(z['stop_probability']>=.5 for z in pos)}/{len(pos)}",
                          f"{sum(z['stop_probability']>=.5 for z in neg)}/{len(neg)}"))
fit_case_table = table(("组","种子","远段左右顺序正确","第 6–10 点平均横向差中位数 m",
                         "正确目标终点过阈值","错误目标终点过阈值"), fit_cases)
counts = {q:sum(a["project_success"] for a in r["T1"] if a["arm"]==q) for q in ("equal","near")}
ret = {a["arm"]:a for a in r["T3"] if a["split"]=="recheck"}
ood = {arm: [a for a in r["T3"] if a["split"]=="unseen_layout" and a["arm"]==arm]
       for arm in ("Bmatched","Near")}
ood_counts = "、".join(f"{arm} 到达 {sum(a['goal_entered'] for a in group)}/2、"
                       f"自主锁停且区内静止满 1 s {sum(a['success'] for a in group)}/2"
                       for arm,group in ood.items())
data_count = sum(a["n"] for a in g["runs"].values())
result = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>果园控制感知监督小试</title>
<style>
body{{margin:0;background:#fafcf9;color:#19271f;font:1rem/1.65 system-ui,sans-serif}}main{{max-width:1090px;margin:auto;padding:2.1rem 1.1rem 4rem}}
h1,h2,h3{{line-height:1.24}}h1{{font-size:clamp(1.75rem,4vw,2.7rem);margin-bottom:.4em}}h2{{margin-top:2em}}
a{{color:#245c3d}}.sub,figcaption{{color:#4e6256}}figure{{margin:1rem 0}}img{{display:block;width:100%;height:auto}}
.scroll{{overflow:auto;margin:.8rem 0 1.2rem}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{text-align:left;padding:.46rem .65rem;border-bottom:1px solid #d9e2d8;white-space:nowrap}}th{{background:#eaf2e9}}
</style></head><body><main>
<h1>果园控制感知监督小试</h1>
<p class="sub">6 个 T1 回合 · 13 个 T3 回合 · {data_count:,} 个历史 T1 同状态逐路点对照帧</p>
<p>等权与近段加权分别通过 {counts["equal"]}/3 和 {counts["near"]}/3 个 T1 闭环回合。Bmatched 在历史右起点的完整复测中锁停于正确目标区内并实测连续停稳 {fmt(ret["Bmatched"]["in_zone_still_final_s"])} s，最终距目标 {fmt(ret["Bmatched"]["final_distance_m"],3)} m。</p>

<h2>T1 同状态路点误差</h2>
<p>对空干预、全部专家替换和前四点替换，共五份完整记录，在每次实际推理所在的位姿比较十个模型路点与专家路径参考。专家世界系轨迹按当前车身纵向站位、限速与 0.5 s 时间间隔取样，再投影到当时的自车系。复算的全路径、前缀分别与日志实际替换值核对。另按训练代码使用当前车速重算中心线路点，并反向转换核验。前者是按站位重采样的专家运行轨迹，后者是训练使用的理想中心线路点，两者纵向间隔可不同。</p>
<p>第三通道原始空干预到推进 {fmt(first["progress"],3)} m、航向 {fmt(first["yaw_deg"],1)}° 时，模型实际使用的 0.70 m 前视点仍在车体左侧 {fmt(first["model_target"]["y"],3)} m，专家参考在右侧 {fmt(abs(first["expert_target"]["y"]),3)} m。同一速度上限下算出的角速度为 {fmt(first["model_target"]["w"],3)} 和 {fmt(first["expert_target"]["w"],3)} rad/s。0.3–2 m 区间内，所有 58 个有效方向对照帧的前视点横向方向相反。第一通道首帧已出现相反方向。</p>
<p>训练集 1,329 帧取自通道 1、2，横偏 5%–95% 分位约为 −0.068 至 −0.007 m。以横偏 ±0.10 m、航向 ±3°、速度 ±0.10 m/s 定义联合邻域，第三通道原始空干预推进 2 m 后的 112 帧均找不到训练邻居。这个邻域统计描述位姿和速度覆盖，无法判断两帧观测的外观是否相似。末路点缺少后继点，曲率记为空。短于 3 cm 的弦段不计算方向和曲率。</p>
<figure><img src="t1_waypoint_errors.png" alt="第三通道按阶段对照前十点纵向、横向、航向及曲率误差"><figcaption>按同一实际观测位姿计算模型与专家差值。阴影标出前四点。</figcaption></figure>
<p><a href="t1_waypoint_errors.csv">逐帧逐点误差 CSV</a> · <a href="t1_paired_frames.jsonl">实际前视点、速度与指令 JSONL</a> · <a href="t1_geometry.json">分段统计与训练覆盖</a></p>

<h2>控制感知路点对照</h2>
<p>只比较等权和一组固定近段权重。前四点 1.3，后六点 0.8，平均点权仍为 1。T1 沿用 geomfusion、原 5 个训练 episode 和 1 个验证 episode，每组 {train_t1["optimizer_steps"]} 次更新，648 批 48 条，24 批 33 条，配对初始化、余弦学习率及 Stop 损失权重一致。历史 geomfusion 使用从 1.0 到 0.6 的递减权重，历史模型留作诊断。T3 等权 Bmatched 与 Near 沿用同一语言条件头和完全相同的旧数据加 56 条动态样本，采样记录逐种子一致。两套头各自沿用原控制器。只对主要路点损失使用上述权重，几何辅助损失和平滑项保持原设置。</p>
<p>T1 使用固定第 24 轮 checkpoint，未见任务保持预先锁定。完成口径为距地头 ≤0.30 m、航向误差 ≤15°、持续低速至少 1 s、模型自主停下且全程无碰撞和激光急停。原评测默认的 0.40 m 判定仍保存在逐回合数据里。</p>
{t1}
<figure><img src="t1_closed_loop.png" alt="三个 T1 回合条件下等权、近段加权轨迹"><figcaption>第三通道旧起点只用于回归。新起点和苹果园 seed 43 第二通道是独立闭环用例。</figcaption></figure>
<p>验证集为通道 2 的负向扰动 episode。另从其与正向扰动 episode 中取 28 对入口观测，要求站位差 ≤0.18 m、速度差 ≤0.08 m/s，并满足横向差 ≥0.08 m 或航向差 ≥0.06 rad。固定模型速度输入与其余模态，分别交换缓存的 RGB token 和实际扫描特征。输出是所测头的条件响应，跨帧传感器替换属于诊断。</p>
{probe}
<p>少量近段离线误差下降没有带来这些闭环用例的完成。车体状态覆盖不足和回正方向变化时输出响应偏弱均有直接观测证据。这一轮权重比较止于上述一组，无额外权重搜索。</p>

<h2>Stop 监督平衡及完整停稳复测</h2>
<p>A+、Bmatched、Near、Cmatched、Dmatched 在各配对种子使用相同初始参数、AdamW、{train_t3["optimizer_steps"]} 次更新、Batch 48、恒定学习率 0.001、Stop 损失系数 0.25 和正类权重 {fmt(train_t3["positive_bce_weight"],5)}。末批余数与下一批衔接。Cmatched 只调整同一批动态正负样本采样。Dmatched 复用已采的 53 条困难继续监督，替代约一半动态继续抽样；新增数据采集为零。下表记录实际抽样次数。</p>
{sampling}
<p>同观测复用既有历史 B 的 45 帧诊断数据；每帧 RGB、scan、速度和原任务相同。达到 0.5 的帧数描述单帧分布，闭环仍须连续三帧满足锁停阈值。</p>
{audit_t3}
<p>拟合脚本的旧保留示范用于检查远段语言条件和终点标签。下表的路线指标按配对提示计算第 6–10 点平均横向位置差，左减右为正计方向正确。终点阈值为 0.5。该口径使用同一布局的保留 episode，并带有共享起点条件。</p>
{fit_case_table}
<p>T3 控制保持 p &gt; 0.2 减速、p ≥ 0.5 连续三帧锁停及原速度和前视限制。终止后的零速记录窗口从 1.3 s 延长至 3.2 s。延长窗口发生在判定终止并下发零速后。正确区半径 0.40 m。表内静止时间是以 &lt;0.05 m/s、角速度 &lt;0.08 rad/s 且无大时间戳间断算出的最终连续时长。提前锁停指首次锁停在首次进区前，车辆仍可能靠制动位移进入区内，因此可以同时出现提前锁停和区内停稳。到达后出区记录所有进区后再离开的回合。历史评分和严格 1 s、2 s 实测值均保存在结果 JSON。</p>
{t3}
<figure><img src="t3_closed_loop.png" alt="旧起点补跑、回归及未见 s075 左右停靠闭环轨迹"><figcaption>虚线圆为正确目标，点线圆为另一侧目标。PhysX 接触记录针对已有树干碰撞体。</figcaption></figure>
<p>在旧起点，Cmatched 两次均自主锁停且区内静止满 2 s。历史左起点上 Dmatched 虽然降低同观测过阈值帧数，这次仍在区外提前锁停，右起点则由超时强制零速。确认的是 Bmatched 能在这次右侧重跑停稳。A+ 本次结果与历史相反，单个起点的重复结果存在波动。orchard_s075 的未见布局结果为 {ood_counts}。平衡与困难负样本组在旧起点验证，其迁移表现待测。历史右起点和左回归用例不计为独立泛化。此前的 Oracle 单列，本轮使用自主策略。</p>
<p><a href="t3_fresh_right_recheck.mp4">右侧补跑车载画面对照</a> · <a href="t3_same_observations.json">同观测逐帧结果</a></p>

<h2>实际跟踪分布</h2>
<p>序号按前视点在累积弧长上的插值位置计算，自车原点为 0，0.5 s 乘序号得到标称时域。路径短于 0.70 m 时跟踪器选择第 10 点。表按回合分别统计；帧数和 5%/50%/95% 分位在汇总 JSON 中。前四点能够覆盖部分 T1 跟踪阶段，T3 仍大量使用后六点。</p>
{selection}

<h2>复现与原始数据</h2>
<p><a href="REPRODUCE.txt">复现命令</a> · <a href="results.json">闭环与训练配置汇总</a> · <a href="new_checkpoints.sha256">权重校验和</a> · <a href="experiment_code.patch">代码快照差异</a></p>
<p>首轮 T3 启动时特征复制被中断，留存空文件导致读取失败；完整复制后九个新 T3 权重均成功训练。原有训练数据、模型、场景与直播进程保留。近段权重仅在一个 T1 种子和一个 T3 闭环种子上实测，本页指标以逐回合结果为准。</p>
</main></body></html>"""
(p/"report.html").write_text(result,encoding="utf-8")
