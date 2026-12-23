"""Export the fixed-target and language parking runs to one offline replay."""

import argparse
import base64
import html
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import yaml

from agent import CONFIG


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jpeg(item):
    with Image.open(BytesIO(item.tobytes())) as photo:
        photo.thumbnail((520, 300), Image.Resampling.LANCZOS)
        output = BytesIO()
        photo.save(output, "JPEG", quality=78)
        return base64.b64encode(output.getvalue()).decode("ascii")


def map_image(path):
    info = yaml.safe_load(path.read_text())
    with Image.open(path.parent / info["image"]) as map_file:
        grid = np.asarray(map_file)
    palette = np.full((*grid.shape, 3), (36, 45, 49), dtype=np.uint8)
    palette[grid >= 245] = (66, 91, 82)
    palette[grid <= 10] = (121, 91, 70)
    png = BytesIO()
    Image.fromarray(palette).save(png, "PNG")
    return {
        "image": base64.b64encode(png.getvalue()).decode("ascii"),
        "size_m": [grid.shape[1] * info["resolution"], grid.shape[0] * info["resolution"]],
        "origin": info["origin"],
    }


def load_trial(path, reference, label):
    plan = read_json(path / "agent_plan.json")
    stats = read_json(path / "nav2_metrics.json")
    visual = {item["frame"]: item for item in read_json(path / "visual_trace.json")}
    localized = np.asarray(read_json(path / "amcl_trace.json"))
    plans = read_json(path / "nav2_plans.json")
    episode, = (path / "collection").glob("*.h5")
    with h5py.File(episode) as collected:
        stamps = collected["t"][:]
        images = collected["rgb_jpeg"]
        assert len(stamps) == len(images)
        confirmed = stats["visual_confirmation"]["confirmed_at_sim_s"]
        confirm_index = next((i for i, item in visual.items() if item["time_s"] == confirmed), None)
        used = set(range(0, len(images), 2)) | {len(images) - 1}
        if confirm_index is not None:
            used.add(confirm_index)
        frames = []
        for i in sorted(used):
            stamp = stamps[i]
            loc = localized[np.abs(localized[:, 0] - stamp).argmin(), 1:]
            item = visual.get(i, {})
            match = item.get("scores", {}).get(plan["selected_landmark"])
            frames.append({
                "t": round(float(stamp - stamps[0]), 2), "pose": loc.tolist(),
                "image": jpeg(images[i]), "score": round(match["cosine"], 4) if match else None,
                "matched": item.get("match", False), "confirmed": bool(confirmed is not None and stamp >= confirmed),
            })
        match_reference = None
        if confirm_index is not None:
            ref_id = visual[confirm_index]["scores"][plan["selected_landmark"]]["reference"]
            match_reference = {"image": jpeg(reference[ref_id]), "id": ref_id}
    return {
        "label": label, "plan": plan, "stats": stats, "frames": frames,
        "planned": plans[0]["path"] if plans else [], "observed": localized[:, 1:3].tolist(),
        "reference": match_reference,
    }


def row(values, tag="td"):
    return "<tr>" + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values) + "</tr>"


def table(columns, rows):
    return "<div class='table'><table><thead>" + row(columns, "th") + "</thead><tbody>" + "".join(
        row(values) for values in rows
    ) + "</tbody></table></div>"


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>V7 果园单地标闭环回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#11191b;color:#e9efec;font:16px system-ui,sans-serif}
main{margin:auto;max-width:1160px;padding:24px 20px}h1{font-size:clamp(24px,4vw,37px);margin:0 0 12px}
h2{font-size:18px;margin:0 0 10px}.muted{color:#b1c3ba;font-size:.92em}.table{overflow:auto}
table{width:100%;border-collapse:collapse;margin:0 0 12px;text-align:left}td,th{padding:8px;border-bottom:1px solid #374746}
th{color:#b6dac7}.grid{display:grid;grid-template-columns:1.65fr 1fr;gap:12px;margin:14px 0}
section{background:#202c2e;border:1px solid #374746;border-radius:7px;padding:14px}
img,canvas{width:100%;border-radius:5px;display:block;background:#11191b}#camera{aspect-ratio:16/9}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:10px 0}
button,select{font:inherit;padding:5px 9px;border-radius:4px;border:1px solid #486458;background:#b4dac8;color:#1b3027}
button:disabled{opacity:.5}input{flex:1;min-width:70px;accent-color:#a8d4b6}
figure{max-width:275px;margin:10px 0 0}.positive{color:#b8e5a5}
@media(max-width:740px){.grid{grid-template-columns:1fr}canvas{max-height:440px;object-fit:contain}}
</style></head><body><main>
<h1>V7 A · 蓝顶物资棚单地标闭环</h1>
__METRICS__
<div class="controls"><label for="trial">回合</label><select id="trial"><option>固定地标</option><option>DeepSeek 自然语言</option></select><span id="request"></span></div>
<div class="grid"><section><h2>车载相机</h2><img id="camera" alt="当前 RGB 关键帧">
<div class="controls"><button id="play" type="button">3× 播放</button><button id="jump" type="button">跳到首次确认</button>
<input id="seek" type="range" min="0" value="0" aria-label="回放进度"><output id="clock"></output></div>
<p id="state"></p><figure id="reference"><img id="match" alt="触发确认的历史参考帧"><figcaption class="muted" id="reference-caption"></figcaption></figure></section>
<section><h2>AMCL 定位与 Nav2 规划</h2><canvas id="map" width="420" height="495"></canvas>
<p class="muted">白线是首次 Nav2 规划，绿线是 AMCL 轨迹，黄圈是地图停靠目标。</p></section></div>
<section><h2>方向与歧义对照</h2>__PROBES__
<p class="muted">方向对照使用两组预设地图位姿，只验证任务选择。闭环验收由目标召回、行驶中视觉确认、到达区域和停稳共同决定。</p></section>
</main><script id="data" type="application/json">__DATA__</script>
<script>
const evidence=JSON.parse(document.getElementById('data').textContent);
const byId=id=>document.getElementById(id);
const seek=byId('seek'), selector=byId('trial'), canvas=byId('map'), ctx=canvas.getContext('2d');
const mapImage=new Image();
const map=evidence.map;
const px=x=>29+x*29, py=y=>22+(6.5-y)*25;
const palette={plan:'#dfe7e1',trace:'#98d6ad',goal:'#f3c477'};
function track(points, color, dash=[]){
  ctx.strokeStyle=color;ctx.lineWidth=2;ctx.setLineDash(dash);ctx.beginPath();
  points.forEach(([x,y],i)=>i?ctx.lineTo(px(x),py(y)):ctx.moveTo(px(x),py(y)));ctx.stroke();ctx.setLineDash([]);
}
function current(){return evidence.trials[selector.selectedIndex];}
function show(index){
  const trial=current(), frame=trial.frames[index], [x,y,yaw]=frame.pose;
  byId('camera').src='data:image/jpeg;base64,'+frame.image;
  byId('clock').textContent=frame.t.toFixed(1)+' s';
  byId('state').textContent=(frame.confirmed?'已确认蓝顶物资棚':frame.matched?'图像命中，等待连续帧':'待确认')+
    (frame.score===null?'':' · 图像相似度 '+frame.score.toFixed(4));
  byId('state').className=frame.confirmed?'positive':'muted';
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(mapImage.complete&&mapImage.naturalWidth){
    ctx.drawImage(mapImage,px(map.origin[0]),py(map.origin[1]+map.size_m[1]),map.size_m[0]*29,map.size_m[1]*25);
  }
  track(trial.planned,palette.plan,[5,5]);track(trial.observed,palette.trace);
  const [gx,gy]=trial.stats.goal_map;
  ctx.strokeStyle=palette.goal;ctx.beginPath();ctx.arc(px(gx),py(gy),10,0,Math.PI*2);ctx.stroke();
  ctx.save();ctx.translate(px(x),py(y));ctx.rotate(-yaw);ctx.fillStyle='#f8faf4';ctx.beginPath();
  ctx.moveTo(10,0);ctx.lineTo(-6,5);ctx.lineTo(-6,-5);ctx.closePath();ctx.fill();ctx.restore();
}
let timer=null;
function pause(){clearInterval(timer);timer=null;byId('play').textContent='3× 播放';}
function changeTrial(){
  pause();const trial=current();seek.value=0;seek.max=trial.frames.length-1;
  byId('request').textContent=trial.plan.parser.source==='direct'?'蓝顶物资棚':trial.plan.input;
  byId('jump').disabled=!trial.frames.some(frame=>frame.confirmed);
  byId('reference').hidden=trial.reference===null;
  if(trial.reference){
    byId('match').src='data:image/jpeg;base64,'+trial.reference.image;
    byId('reference-caption').textContent='首次确认匹配的历史帧 '+trial.reference.id;
  }
  show(0);
}
seek.addEventListener('input',()=>{pause();show(Number(seek.value));});
selector.addEventListener('change',changeTrial);
byId('jump').addEventListener('click',()=>{pause();seek.value=current().frames.findIndex(frame=>frame.confirmed);show(Number(seek.value));});
byId('play').addEventListener('click',()=>{
  if(timer!==null){pause();return;}
  if(seek.value===seek.max)seek.value=0;
  show(Number(seek.value));byId('play').textContent='暂停';
  timer=setInterval(()=>{seek.value=Number(seek.value)+1;show(Number(seek.value));if(seek.value===seek.max)pause();},310);
});
mapImage.onload=()=>show(Number(seek.value));mapImage.src='data:image/png;base64,'+map.image;
changeTrial();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--direct", required=True)
    parser.add_argument("--language", required=True)
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    nav = read_json(args.out / "navigation.json")
    with h5py.File(nav["reference_archive"]) as archive:
        trials = [
            load_trial(args.out / args.direct, archive["rgb_jpeg"], "固定地标"),
            load_trial(args.out / args.language, archive["rgb_jpeg"], "DeepSeek 自然语言"),
        ]
    checks = []
    for trial in trials:
        s = trial["stats"]
        checks.append([trial["label"], "通过" if s["reached"] else "未通过",
                       "确认" if s["visual_confirmation"]["confirmed"] else "未确认",
                       f'{s["final_dist"]:.3f} m', f'{s["park_hold_s"]:.2f} s',
                       "有" if s["obstacle_contact"] else "零"])
    names = {key: item["name"] for key, item in cfg["catalog"].items()}
    status_text = {"ready": "可规划", "no_verified_parking_zone": "该目标未登记停靠区",
                   "clarification_needed": "请求澄清", "no_memory_match": "无记忆候选",
                   "unsupported_intent": "当前任务范围外"}
    probes = []
    for name, view in (("right_from_south", "南侧面朝北"), ("right_from_north", "北侧面朝南"),
                       ("ambiguous", "无方位"), ("unindexed", "无方位"), ("compound_retry", "多阶段")):
        case_path = args.out / name / "agent_plan.json"
        if case_path.exists():
            p = read_json(case_path)
            probes.append([p["input"], view, "、".join(names[n] for n in p["resolved_candidates"]) or "—",
                           status_text.get(p["status"], p["status"])])
    payload = json.dumps({"map": map_image(Path(nav["map"])), "trials": trials}, ensure_ascii=False)
    rendered = PAGE.replace("__DATA__", payload.replace("<", "\\u003c")).replace(
        "__METRICS__", table(["回合", "到达", "视觉", "停车位置误差", "连续停稳", "受监控接触"], checks)
    ).replace("__PROBES__", table(["指令", "参照", "筛选结果", "判定"], probes))
    (args.out / "v7-agent-parking-review.html").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
