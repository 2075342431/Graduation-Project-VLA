"""Render the ordered mission with camera, path, stage changes and diagnostic evidence."""

import argparse
from html import escape
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from planning import ROOT, SPEC

sys.path.insert(0, str(ROOT / "scripts"))
from research.v7_agent.report import jpeg, map_image, table


def image_figure(encoded, caption):
    label = escape(caption, quote=True)
    return (f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{label}" loading="lazy">'
            f'<figcaption>{label}</figcaption></figure>')

EVENT_NAMES = {
    "early_supply": "提前确认物资棚",
    "active_irrigation": "确认红色灌溉罐",
    "inspection_completed": "到达经过点，巡检完成",
    "parking_phase_armed": "转入物资棚停靠",
    "active_supply": "停车阶段重新确认物资棚",
    "mission_finished": "任务完成",
}
NAMES = {"irrigation": "红色灌溉罐", "supply": "蓝顶物资棚", "north_barn": "北侧红谷仓"}
NAMES.update({f"lane_{i}": f"{i} 号果行" for i in range(1, 6)})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect_trial(path, title):
    metrics = read(path / "sequence_metrics.json")
    events = read(path / "events.json")
    plans = read(path / "plans.json")
    route = read(path / "mapped_route.json")
    localization = np.asarray(read(path / "amcl_trace.json"))
    capture, = (path / "collection").glob("*.h5")
    with h5py.File(capture) as archive:
        times = archive["t"][:]
        images = archive["rgb_jpeg"]
        assert len(times) == len(images) and np.all(np.diff(times) > 0)
        start = float(times[0])
        marks, indexes = [], set(range(0, len(times), 4)) | {len(times) - 1}
        for event in events:
            kind = event["event"]
            if kind == "visual_confirmed":
                kind = "active_" + event["landmark"] if event["active"] else "early_supply"
                if not event["active"] and event["landmark"] != "supply":
                    continue
            if kind in EVENT_NAMES:
                stamp = event.get("frame_time_s", event["time_s"])
                next_frame = min(int(np.searchsorted(times, stamp)), len(times) - 1)
                idx = event.get("frame", next_frame)
                indexes.add(idx)
                marks.append({
                    "name": EVENT_NAMES[kind], "time": round(stamp - start, 2),
                    "source_frame": idx, "kind": kind,
                })
        selected = sorted(indexes)
        placement = {idx: n for n, idx in enumerate(selected)}
        for mark in marks:
            mark["index"] = placement[mark.pop("source_frame")]
        activated = next(event["time_s"] for event in events if event["event"] == "parking_phase_armed")
        frames = []
        for idx in selected:
            row = localization[np.abs(localization[:, 0] - times[idx]).argmin()]
            frames.append({
                "t": round(float(times[idx] - start), 2), "pose": row[1:].tolist(),
                "image": jpeg(images[idx]), "phase": "巡检灌溉罐" if times[idx] < activated else "物资棚停靠",
            })

    first = {}
    for plan in plans:
        first.setdefault(plan["leg"], plan["path"])
    return {
        "label": title, "marks": marks, "frames": frames, "first_plans": first, "trace": localization[:, 1:3].tolist(),
        "goals": [route["stages"][0]["goal_map"], route["park_goal_map"]], "metrics": metrics,
        "request": read(path / "agent_plan.json")["input"],
    }


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V7 果园两地标顺序任务回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#121a1b;color:#eaf1ec;font:16px system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:24px 18px}h1{font-size:clamp(23px,4vw,37px);margin:0 0 10px}
h2{font-size:18px;margin-top:0}.muted{color:#b4c7be;font-size:.93em}.table{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:left}th,td{padding:8px;border-bottom:1px solid #3a4a48}th{color:#b7d9ca}
.grid{display:grid;grid-template-columns:1.5fr 1fr;gap:14px;margin:14px 0}
section{background:#1f2c2d;padding:14px;border:1px solid #334746;border-radius:8px;margin-bottom:12px}
img,canvas{display:block;width:100%;border-radius:6px;background:#131a1c}#photo{aspect-ratio:16/9}
.controls{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:9px 0}
button,select{font:inherit;padding:5px 8px;border-radius:5px;border:1px solid #5a7566;background:#bedfcc;color:#19312a}
#play{min-width:75px}input{accent-color:#a8d1b4;min-width:80px;flex:1}
figure{max-width:350px;margin:0}figcaption{color:#bad1c6;font-size:.88em;margin:3px 0 8px}.events button{background:#334d44;color:#dfede5}
@media(max-width:760px){.grid{grid-template-columns:1fr}canvas{max-height:420px;object-fit:contain}}
</style></head><body><main>
<h1>V7 A · 先确认灌溉罐，再到物资棚停稳</h1>
__RESULTS__
<div class="controls"><label for="trial">对照回合</label><select id="trial">
<option>固定序列</option><option>DeepSeek 自然语言</option><option>提前看到物资棚</option></select>
<span class="muted" id="request"></span></div>
<div class="grid"><section><h2>车载前向相机</h2><img id="photo" alt="当前回放关键帧">
<div class="controls"><button id="play">5× 播放</button><input type="range" id="seek" min="0" value="0" aria-label="回放时间轴">
<output id="clock"></output></div><p><strong id="phase"></strong> <span class="muted" id="observation"></span></p>
<div class="controls events" id="events"></div></section>
<section><h2>地图与导航轨迹</h2><canvas id="map" width="500" height="640" aria-label="以 AMCL 位姿显示的地图轨迹"></canvas>
<p class="muted">紫色虚线为巡检规划，蓝色虚线为停靠规划，绿色为 AMCL 轨迹。圆点标出两处任务目标。</p></section></div>
__DIAGS__
<script id="payload" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('payload').textContent);
const el=id=>document.getElementById(id), seek=el('seek'), trial=el('trial'), canvas=el('map'), ctx=canvas.getContext('2d');
const m=data.map, scale=Math.min((canvas.width-28)/m.size_m[0],(canvas.height-28)/m.size_m[1]);
const ox=(canvas.width-m.size_m[0]*scale)/2, oy=(canvas.height-m.size_m[1]*scale)/2;
const sx=x=>ox+(x-m.origin[0])*scale, sy=y=>oy+(m.origin[1]+m.size_m[1]-y)*scale;
const mapImage=new Image();
const active=()=>data.trials[trial.selectedIndex];
function draw(points,color,mode=[]){
  ctx.beginPath();ctx.lineWidth=2.15;ctx.strokeStyle=color;ctx.setLineDash(mode);
  points.forEach(([x,y],i)=>i?ctx.lineTo(sx(x),sy(y)):ctx.moveTo(sx(x),sy(y)));
  ctx.stroke();ctx.setLineDash([]);
}
function show(index){
  const run=active(), f=run.frames[index], [x,y,yaw]=f.pose;
  const mark=run.marks.filter(mark=>mark.index<=index).at(-1);
  el('photo').src='data:image/jpeg;base64,'+f.image;
  el('clock').textContent=f.t.toFixed(1)+' s';el('phase').textContent=f.phase;
  el('observation').textContent=mark?' · '+mark.name:'';
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(mapImage.complete&&mapImage.naturalWidth)ctx.drawImage(mapImage,ox,oy,m.size_m[0]*scale,m.size_m[1]*scale);
  Object.entries(run.first_plans).forEach(([leg,path])=>draw(path,leg.startsWith('irrigation')?'#cbb7e9':'#96c5f6',[5,4]));
  draw(run.trace,'#9de0a6');
  run.goals.forEach(([gx,gy],i)=>{ctx.beginPath();ctx.fillStyle=i?'#91bff0':'#dbc1ef';ctx.arc(sx(gx),sy(gy),5,0,2*Math.PI);ctx.fill();});
  ctx.save();ctx.translate(sx(x),sy(y));ctx.rotate(-yaw);ctx.fillStyle='#fff8d7';ctx.beginPath();
  ctx.moveTo(10,0);ctx.lineTo(-6,5);ctx.lineTo(-6,-5);ctx.closePath();ctx.fill();ctx.restore();
}
let timer=null;
function pause(){clearInterval(timer);timer=null;el('play').textContent='5× 播放';}
function select(){
  pause();const run=active();seek.max=run.frames.length-1;seek.value=0;
  el('request').textContent=run.request??'按固定任务序列执行';
  el('events').replaceChildren(...run.marks.map(mark=>{
    const b=document.createElement('button');b.type='button';b.textContent=mark.name;
    b.addEventListener('click',()=>{pause();seek.value=mark.index;show(mark.index);});return b;
  }));
  show(0);
}
seek.addEventListener('input',()=>{pause();show(Number(seek.value));});
trial.addEventListener('change',select);
el('play').addEventListener('click',()=>{
  if(timer!==null){pause();return;}
  if(seek.value===seek.max)seek.value=0;
  show(Number(seek.value));el('play').textContent='暂停';
  timer=setInterval(()=>{seek.value=Number(seek.value)+1;show(Number(seek.value));if(seek.value===seek.max)pause();},395);
});
mapImage.onload=()=>show(Number(seek.value));mapImage.src='data:image/png;base64,'+m.image;select();
</script></main></body></html>"""


def make_diagnostics(path):
    diag = read(path / "diagnostics.json")
    pose, look = diag["pose_stress"], diag["lookalike"]
    example = next(item for item in look["frames"] if item["episode"] == "negative_10" and item["frame"] == 2)
    with h5py.File(example["archive"]) as archive:
        figure = image_figure(jpeg(archive["rgb_jpeg"][example["frame"]]), "相似棚架负例，未确认蓝顶物资棚")
    rows = [
        [item["episode"], NAMES[item["truth"]], NAMES[item["biased_pose"]],
         "、".join(NAMES[vote] for vote in item["visual_votes"]), NAMES[item["proposed"]] if item["proposed"] else "未确认"]
        for item in pose["rows"]
    ]
    return (
        "<section><h2>离线对照</h2>"
        f'<p>相似棚架等 {look["episodes"]} 个回合共 {look["tested"]} 张冻结查询，'
        f'与闭环相同的单帧确认门槛放行 {look["accepted"]} 张。</p>{figure}'
        f'<p>注入定位偏差后，位置投票判对 {pose["biased_pose_correct"]}/{pose["episodes"]} 个回合。'
        f'只在三张相机图像同意时提出纠偏，可纠正 {pose["corrected_pose_errors"]} 次位置误选，'
        f'视觉候选仍有 {pose["consistent_visual_wrong"]} 次错误、{pose["unconfirmed"]} 次未确认。'
        '此次对照在冻结数据中执行。</p>'
        + table(["回合", "真实果行", "偏差位姿首选", "三帧图像首选", "视觉候选"], rows) + "</section>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixed", default="fixed")
    parser.add_argument("--language", default="language")
    parser.add_argument("--early", default="early_shed")
    args = parser.parse_args()
    routes = ((args.fixed, "固定序列"), (args.language, "DeepSeek 自然语言"), (args.early, "提前看到物资棚"))
    trials = [collect_trial(args.out / folder, title) for folder, title in routes]
    fixture = read(SPEC)
    nav = read(ROOT / fixture["navigation"])
    metrics = []
    for run in trials:
        s = run["metrics"]
        delta = lambda stamp: f'{stamp-s["sim_start_s"]:.1f} s' if stamp is not None else "—"
        metrics.append([run["label"], delta(s["early_supply_confirmed_at_sim_s"]),
                        delta(s["irrigation_confirmed_at_sim_s"]), delta(s["supply_confirmed_at_sim_s"]),
                        f'{s["final_distance_m"]:.3f} m', f'{s["park_hold_s"]:.2f} s',
                        "通过" if s["success"] else "未通过"])
    payload = json.dumps({"map": map_image(Path(nav["map"])), "trials": trials}, ensure_ascii=False)
    rendered = PAGE.replace("__DATA__", payload.replace("<", "\\u003c")).replace(
        "__RESULTS__", table(["回合", "提前确认棚", "确认灌溉罐", "停车阶段确认棚", "停车误差", "停稳", "结果"], metrics)
    ).replace("__DIAGS__", make_diagnostics(args.out))
    (args.out / "v7-ordered-inspection-review.html").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
