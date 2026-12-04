"""核对 V7 空图探索覆盖、记忆同步和可离线回放。"""

import argparse
import base64
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[3]


def lane_audit(scene, trace):
    layout_file = scene.parent / "source" / "layouts.json"
    layout = json.loads(layout_file.read_text(encoding="utf-8"))["A"]
    lane_n = layout["aisles"] // 2
    entry = layout["entry_x"]
    extra = (layout["main_width"] - layout["clearance"]) / 2
    start = layout["south"] + layout["headland"] / 2
    length = int(layout["work_length"])
    bins = np.floor(trace[:, 2] - start).astype(int)
    lanes = []
    for i in range(-lane_n, lane_n + 1):
        center = entry + i * layout["pitch"] + (math.copysign(extra, i) if i else 0.0)
        half = layout["main_width"] / 2 if i == 0 else layout["clearance"] / 2
        in_lane = (np.abs(trace[:, 1] - center) <= half) & (bins >= 0) & (bins < length)
        measured = sorted(set(bins[in_lane].tolist()))
        lanes.append({"lane": i + lane_n + 1, "center_x_m": center,
                      "occupied_length_bins": len(measured), "total_length_bins": length,
                      "unsampled_meter_indices_from_south": sorted(set(range(length)) - set(measured))})
    return lanes


def map_image(grid, colored=False):
    if not colored:
        return Image.fromarray(np.flipud(np.where(grid < 0, 127, np.where(grid >= 65, 0, 254))).astype(np.uint8))
    values = np.flipud(grid)
    color = np.full((*values.shape, 3), (43, 54, 60), dtype=np.uint8)
    color[(values >= 0) & (values <= 25)] = (93, 121, 108)
    color[values > 25] = (166, 117, 78)
    return Image.fromarray(color)


def export_map(out, grid, name, resolution, origin):
    map_image(grid).save(out / f"{name}.pgm")
    (out / f"{name}.yaml").write_text(yaml.safe_dump({
        "image": f"{name}.pgm", "mode": "trinary", "resolution": resolution,
        "origin": [*origin, 0.0], "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25,
    }, sort_keys=False), encoding="utf-8")


def preview_map(grid):
    buffer = BytesIO()
    map_image(grid, colored=True).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def preview_cloud(points, sensor_z):
    image = Image.new("RGB", (504, 185), "#11191b")
    ink = ImageDraw.Draw(image)

    def project(x, y, z):
        return 205 + 20 * (0.73*x - y), 135 - 26*z - 7*(x + 0.40*y)

    for x in range(-2, 9, 2):
        ink.line([project(x, -4, -sensor_z), project(x, 4, -sensor_z)], fill="#30423f")
    for y in range(-4, 5, 2):
        ink.line([project(-2, y, -sensor_z), project(8, y, -sensor_z)], fill="#30423f")
    x, y, z = points["x"], points["y"], points["z"]
    draw = np.flatnonzero((x > -2.5) & (x < 9) & (np.abs(y) < 5.2) & (z < 3))
    for index in draw:
        px, py = project(x[index], y[index], z[index])
        h = float(np.clip((z[index] + sensor_z) / 2.2, 0, 1))
        ink.point((int(px), int(py)), fill=(int(90 + 151*h), int(174 - 31*h), int(168 - 92*h)))
    cx, cy = project(0, 0, 0)
    ink.ellipse((cx-4, cy-4, cx+4, cy+4), fill="#f2f7f4")
    return image


def summarize_cloud(memory, keys, bounds, out):
    group = memory.get("lidar_3d")
    if group is None:
        return {}, {}
    cloud_times = group["time_s"][:]
    pose = group["sensor_pose_map_xyz_xyzw"][:]
    offsets = group["offsets"][:]
    points = group["points_xyz_ring"][:]
    assert len(cloud_times) == len(memory["time_s"]) == len(pose)
    assert len(offsets) == len(cloud_times) + 1 and offsets[-1] == len(points)
    delta = np.abs(cloud_times - memory["time_s"][:])
    assert float(delta.max()) <= 0.08
    xyz = np.column_stack((points["x"], points["y"], points["z"]))
    assert np.isfinite(xyz).all()
    support = []
    renditions = {}
    voxel = 0.10
    for index, transform in enumerate(pose):
        left, right = offsets[index:index+2]
        world = Rotation.from_quat(transform[3:]).apply(xyz[left:right]) + transform[:3]
        keep = ((world[:, 0] >= bounds[0]) & (world[:, 0] < bounds[2]) & (world[:, 1] >= bounds[1])
                & (world[:, 1] < bounds[3]) & (world[:, 2] >= 0.13) & (world[:, 2] <= 3.0))
        support.append(np.floor(world[keep] / voxel).astype(np.int32))
        if index in keys:
            buffer = BytesIO()
            preview_cloud(points[left:right], transform[2]).save(buffer, format="PNG")
            renditions[index] = base64.b64encode(buffer.getvalue()).decode("ascii")
    occupied, counts = np.unique(np.concatenate(support), axis=0, return_counts=True)
    np.savez_compressed(out / "lidar_3d_return_voxels.npz", frame_id="map", resolution_m=voxel,
                        voxel_indices_xyz=occupied, return_counts=counts, height_bounds_m=[0.13, 3.0])
    return {
        "lidar_3d_keyframes": len(cloud_times),
        "lidar_3d_points": int(len(points)),
        "lidar_3d_ring_ids_observed": np.unique(points["ring"]).tolist(),
        "max_rgb_cloud_gap_s": float(delta.max()),
        "lidar_3d_aboveground_occupied_voxels": int(len(occupied)),
    }, renditions


def audit_crop_guards(scene, trace, occupancy, origin, resolution):
    metadata = json.loads((scene / "metadata.json").read_text(encoding="utf-8"))
    strips = metadata.get("crop_row_guards", ())
    if not strips:
        return {}
    x = origin[0] + (np.arange(occupancy.shape[1]) + 0.5) * resolution
    y = origin[1] + (np.arange(occupancy.shape[0]) + 0.5) * resolution
    beds = np.zeros(occupancy.shape, dtype=bool)
    footprints = np.zeros(len(trace), dtype=bool)
    events = []
    for strip in strips:
        left, bottom, right, top = strip["bounds_xyxy"]
        beds |= ((x >= left) & (x <= right))[None, :] & ((y >= bottom) & (y <= top))[:, None]
        footprints |= ((trace[:,1] >= left) & (trace[:,1] <= right)
                       & (trace[:,2] >= bottom) & (trace[:,2] <= top))
        mid = (left + right) / 2
        for a, b in zip(trace, trace[1:]):
            if a[1] < mid <= b[1] or b[1] < mid <= a[1]:
                part = (mid - a[1]) / (b[1] - a[1])
                xy = a[2] + part * (b[2] - a[2])
                if bottom < xy < top:
                    events.append({"strip": strip["id"], "x": mid, "y": xy,
                                   "time_s": a[0] - trace[0,0] + part * (b[0] - a[0])})
    return {
        "non_crop_known_fraction": float(np.mean(occupancy[~beds] >= 0)),
        "evaluated_crop_strip_bounds": [strip["bounds_xyxy"] for strip in strips],
        "crop_strip_robot_center_samples": int(footprints.sum()),
        "crop_strip_midline_crossings": sorted(events, key=lambda item: item["time_s"]),
    }


def artifacts(out):
    report = json.loads((out / "exploration_metrics.json").read_text(encoding="utf-8"))
    trace = np.asarray(json.loads((out / "trace.json").read_text(encoding="utf-8")))
    versions = sorted((out / "maps").glob("*.npz"))
    assert versions and len(trace) >= 2 and report["keyframes"]
    with np.load(versions[-1]) as saved:
        occupancy, raw = saved["occupancy"], saved["slam_occupancy"]
        origin, resolution = saved["origin"].tolist(), float(saved["resolution"])
    export_map(out, occupancy, "exploration_survey_map", resolution, origin)
    export_map(out, raw, "slam_observed_map", resolution, origin)
    if (out / "maps/0001.npz").is_file():
        with np.load(out / "maps/0001.npz") as initial:
            initial_known = int((initial["occupancy"] >= 0).sum())
    else:
        initial_known = None
    views = defaultdict(list)
    frames = []
    raster = {}
    with h5py.File(out / "memory.h5") as memory:
        stamps, scan_stamps = memory["time_s"][:], memory["scan_time_s"][:]
        poses, map_versions = memory["base_pose_map_xy_yaw"][:], memory["map_version"][:]
        scans = memory["scan_m"][:]
        vals = scans[np.isfinite(scans) & (scans > 0)]
        assert (len(stamps) == len(scan_stamps) == len(poses) == len(scans)
                == len(map_versions) == report["keyframes"])
        assert np.all(np.diff(stamps) > 0) and all(0 <= v < len(versions) for v in map_versions)
        for x, y, yaw in poses:
            views[(math.floor(x), math.floor(y))].append(yaw)
        count = min(len(stamps), 95)
        picks = np.unique(np.linspace(0, len(stamps) - 1, count).round().astype(int))
        cloud_info, previews = summarize_cloud(memory, set(picks), report["scope"]["work_area_map_xyxy"], out)
        for index in picks:
            image = memory["rgb_jpeg"][index].tobytes()
            assert cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR) is not None
            version = int(map_versions[index])
            if version not in raster:
                with np.load(versions[version]) as snapshot:
                    raster[version] = preview_map(snapshot["occupancy"])
            frame = {"t": float(stamps[index] - stamps[0]), "xy_yaw": poses[index].tolist(),
                     "map": version, "image": base64.b64encode(image).decode("ascii")}
            if index in previews:
                frame["cloud_preview"] = previews[index]
            frames.append(frame)
        assert len({frame["image"] for frame in frames}) >= min(5, len(frames))
        sync = {"max_rgb_scan_gap_s": float(np.max(np.abs(stamps - scan_stamps))),
                "min_valid_lidar_m": float(vals.min()) if vals.size else None}
    opposing_cells = sum(any(math.cos(a - b) <= -0.5 for i, a in enumerate(angles) for b in angles[i+1:])
                         for angles in views.values())
    scene = ROOT / report["scope"]["scene_dir"]
    lanes = lane_audit(scene, trace)
    row_checks = audit_crop_guards(scene, trace, occupancy, origin, resolution)
    lower, upper = np.asarray(report["scope"]["work_area_map_xyxy"]).reshape(2, 2)
    xy = trace[:, 4:6]
    boundary = np.minimum(xy - lower, upper - xy).min(axis=1)
    total = int(occupancy.size)
    known = int((occupancy >= 0).sum())
    scores = {
        **report, **sync, **cloud_info, **row_checks, "initial_sensor_fused_known_fraction": initial_known / total if initial_known else None,
        "survey_known_area_m2": known * resolution**2, "unknown_area_m2": (total - known) * resolution**2,
        "slam_native_known_fraction": float(np.mean(raw >= 0)), "survey_known_fraction": known / total,
        "map_resolution_m": resolution, "map_origin_xy": origin,
        "min_robot_center_to_work_area_edge_m": float(boundary.min()),
        "track_samples_outside_work_area": int((boundary < 0).sum()),
        "ground_truth_distance_m": float(np.linalg.norm(np.diff(trace[:, 1:3], axis=0), axis=1).sum()),
        "position_cells_with_opposite_views": opposing_cells,
        "observed_position_cells": len(views),
        "lane_drive_coverage_audit": lanes,
        "lane_bin_coverage_fraction": sum(lane["occupied_length_bins"] for lane in lanes)
        / sum(lane["total_length_bins"] for lane in lanes),
    }
    (out / "coverage.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload = {
        "frames": frames, "maps": raster, "origin": origin, "size": [occupancy.shape[1], occupancy.shape[0]],
        "resolution": resolution, "path": (trace[::3, [0, 4, 5]] - [trace[0, 0], 0, 0]).tolist(),
        "guards": scores.get("evaluated_crop_strip_bounds", []),
    }
    audit = out / "traversability_audit.json"
    crossings = json.loads(audit.read_text(encoding="utf-8"))["crossings"] if audit.is_file() else []
    (out / "v7-a-exploration.html").write_text(render(payload, scores, crossings), encoding="utf-8")
    print(json.dumps(scores, ensure_ascii=False, indent=2))


def render(payload, scores, crossings):
    template = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#11191b;color:#e6eeea;font:16px system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:26px 18px}h1{margin:0;font-size:clamp(1.6rem,4vw,2.35rem)}
h2{margin:0 0 12px;font-size:1.03rem}.note,output{color:#b8c8c0}.grid{display:grid;
grid-template-columns:minmax(0,1.8fr) minmax(245px,1fr);gap:15px}.panel{padding:14px;
background:#1c282a;border:1px solid #33443f;border-radius:9px}#camera{width:100%;display:block;
aspect-ratio:16/9;object-fit:contain;border-radius:5px;background:#101719}canvas,#map-preview{display:block;
width:100%;height:auto;max-height:500px;margin:auto;object-fit:contain}[hidden]{display:none!important}.controls{display:flex;
align-items:center;gap:9px;margin-top:13px}button{background:#b9dccc;color:#12211b;
border:0;border-radius:5px;padding:8px 10px;font:inherit;cursor:pointer}input{min-width:0;
flex:1;accent-color:#b9dccc}figure{margin:0}.legend{font-size:.88rem;margin:.5rem 0 0}
.warning{color:#f3d7a0;background:#392e1e;padding:11px 14px;border-radius:6px}
.cloud-preview{width:100%;display:block;margin-top:5px;border-radius:5px}
h3{font-size:1rem;margin:12px 0 0}.audit{margin-top:15px}table{width:100%;border-collapse:collapse;text-align:left}
th,td{padding:8px 10px;border-bottom:1px solid #33443f}
@media(max-width:670px){.grid{grid-template-columns:1fr}}
</style></head><body><main>
<h1>__TITLE__</h1>
<p class="note">__SUMMARY__</p>
__TRAVERSABILITY__
<div class="grid">
<section class="panel"><h2>车载前向相机</h2><img id="camera" src="data:image/jpeg;base64,__FIRST_CAMERA__" alt="选中时刻的前向相机关键帧">
<div class="controls"><button id="play" type="button">快放</button><input type="range" id="seek" min="0" value="0" aria-label="回放进度">
<output id="stamp">0.0 s</output></div><p id="meta" class="note legend"></p>__CLOUD_PREVIEW__</section>
<section class="panel"><h2>同步栅格与定位轨迹</h2>
<img id="map-preview" src="data:image/png;base64,__FIRST_MAP__" alt="探索起点的占据栅格">
<canvas id="map" width="360" height="460" aria-label="探索期间的逐版占据栅格和实测行驶轨迹" hidden></canvas>
<p class="note legend">绿色为已观测自由区，灰色为未知区，棕色为占据格，黄色为 SLAM 定位轨迹。__GUARD_LEGEND__</p>
</section></div>
<section class="panel audit"><h2>覆盖与漏扫</h2>
<p class="note">__COVERAGE__</p>
<table><thead><tr><th>果行</th><th>车体经过的 1 m 分段</th></tr></thead>
<tbody>__LANES__</tbody></table></section></main>
<script type="application/json" id="session">__DATA__</script>
<script>
(() => {
const d=JSON.parse(document.getElementById('session').textContent);
const camera=document.getElementById('camera'), seek=document.getElementById('seek');
const stamp=document.getElementById('stamp'), play=document.getElementById('play');
const meta=document.getElementById('meta'), canvas=document.getElementById('map');
const preview=document.getElementById('map-preview');
const ctx=canvas.getContext('2d'), images=new Map();
if(!ctx)return;
const w=d.size[0]*d.resolution,h=d.size[1]*d.resolution,scale=Math.min((canvas.width-34)/w,(canvas.height-34)/h);
const left=(canvas.width-w*scale)/2,mapTop=(canvas.height-h*scale)/2;
const sx=x=>left+(x-d.origin[0])*scale, sy=y=>mapTop+(d.origin[1]+h-y)*scale;
seek.max=d.frames.length-1;
function render(idx) {
  const f=d.frames[idx];
  camera.src='data:image/jpeg;base64,'+f.image;stamp.textContent=f.t.toFixed(1)+' s';
  const cloud=document.getElementById('lidar-preview');
  if(cloud&&f.cloud_preview)cloud.src='data:image/png;base64,'+f.cloud_preview;
  meta.textContent='地图版本 '+f.map+' · 位姿 ('+f.xy_yaw[0].toFixed(2)+', '+f.xy_yaw[1].toFixed(2)+') m';
  ctx.clearRect(0,0,canvas.width,canvas.height);
  let p=images.get(f.map);
  if(!p){
    p=new Image();images.set(f.map,p);p.onload=()=>{if(Number(seek.value)===idx)render(idx);};
    p.src='data:image/png;base64,'+d.maps[f.map];
  }
  if(p.complete&&p.naturalWidth){
    canvas.hidden=false;preview.hidden=true;ctx.drawImage(p,left,mapTop,w*scale,h*scale);
    ctx.strokeStyle='#df9368';ctx.lineWidth=1;ctx.setLineDash([3,3]);
    for(const [a,b,c,e] of d.guards){
      const l=Math.max(a,d.origin[0]), r=Math.min(c,d.origin[0]+w);
      if(r>l)ctx.strokeRect(sx(l),sy(e),sx(r)-sx(l),sy(b)-sy(e));
    }
    ctx.setLineDash([]);
  }
  ctx.beginPath();ctx.lineWidth=2.3;ctx.strokeStyle='#f4d57c';let drawn=0;
  for(const [t,x,y] of d.path){
    if(t>f.t+0.35)break;
    if(drawn++)ctx.lineTo(sx(x),sy(y));else ctx.moveTo(sx(x),sy(y));
  }
  ctx.stroke();
  const [x,y,yaw]=f.xy_yaw;ctx.save();ctx.translate(sx(x),sy(y));ctx.rotate(-yaw);
  ctx.fillStyle='#f1f6f2';ctx.beginPath();ctx.moveTo(10,0);ctx.lineTo(-5,5);ctx.lineTo(-5,-5);ctx.closePath();ctx.fill();ctx.restore();
}
let timer=null;
function pause(){if(timer!==null){clearInterval(timer);timer=null;}play.textContent='快放';}
seek.addEventListener('input',()=>{pause();render(Number(seek.value));});
play.addEventListener('click',()=>{
  if(timer!==null){pause();return;}
  if(seek.value===seek.max)seek.value=0;
  render(Number(seek.value));play.textContent='暂停';
  timer=setInterval(()=>{
    seek.value=Number(seek.value)+1;render(Number(seek.value));
    if(seek.value===seek.max)pause();
  },320);
});
render(0);
})();
</script></body></html>
"""
    heading = (f'{scores["elapsed_sim_s"]:.0f} 仿真秒 · {scores["keyframes"]} 帧空间观测 · '
               f'融合栅格已知 {scores["survey_known_fraction"]:.2%} · 到达 {scores["nav2_arrived"]} 处自主目标')
    coverage = (f'原始 SLAM 栅格已知 {scores["slam_native_known_fraction"]:.1%}，'
                f'融合地图仍有 {scores["unknown_area_m2"]:.2f} m² 未观测。')
    rows = "".join(f'<tr><td>{lane["lane"]} 号行</td><td>{lane["occupied_length_bins"]} / '
                   f'{lane["total_length_bins"]}</td></tr>' for lane in scores["lane_drive_coverage_audit"])
    notice = ""
    if crossings:
        first_crossing = crossings[0]["seconds_since_trace_start"]
        notice = (f'<p class="warning">修复前记录。行中穿越种植带中线共 {len(crossings)} 次，'
                  f'首次发生在 {first_crossing:.1f} 仿真秒。该回合用于问题复核。</p>')
    first = payload["frames"][0]
    cloud_html = ""
    page_title = "V7 果园空图自主探索"
    if "cloud_preview" in first:
        page_title = "V7 果园围栏修正版 · 三维雷达重扫"
        cloud_html = ('<h3>车载三维点云 · 高度着色</h3><img id="lidar-preview" class="cloud-preview" '
                      'alt="当前时刻的实测多线激光点云" src="data:image/png;base64,' + first["cloud_preview"] + '">')
        coverage += (f' 三维点云体素 {scores["lidar_3d_aboveground_occupied_voxels"]:,} 个，'
                     f'行中跨越次数 {len(scores["crop_strip_midline_crossings"])}。')
    guard_legend = "橙色虚线为种植带边界。" if payload["guards"] else ""
    return (template.replace("__TITLE__", page_title).replace("__GUARD_LEGEND__", guard_legend)
            .replace("__SUMMARY__", heading).replace("__COVERAGE__", coverage)
            .replace("__CLOUD_PREVIEW__", cloud_html)
            .replace("__FIRST_CAMERA__", first["image"]).replace("__FIRST_MAP__", payload["maps"][first["map"]])
            .replace("__TRAVERSABILITY__", notice)
            .replace("__LANES__", rows).replace("__DATA__", json.dumps(payload, separators=(",", ":"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    artifacts(args.out)


if __name__ == "__main__":
    main()
