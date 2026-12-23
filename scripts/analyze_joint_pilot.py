"""Check the joint field pilot and score the paired orchard expert recordings."""

import argparse
import io
import json
import math
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

from diagnose_field_vision import edge_structure, regions


LATERAL = (-0.2, 0.0, 0.2)
YAW = (-0.12, 0.0, 0.12)
STATIONS = ("entry", "middle", "headland")


def field_summary(folder):
    cfg = json.loads((folder / "scene_config.json").read_text())
    camera = json.loads((folder / "camera_info.json").read_text())
    pairs, missing, rows = [], [], []
    ridge = cfg["ridges"][0]
    start, end = ridge["x0"], ridge["x1"]
    for furrow in (0, 1):
        center_y = cfg["furrows"][furrow]["y"]
        for station, x in zip(STATIONS, (start + 0.5, (start + end) / 2, end - 0.5)):
            responses = {}
            for cte in LATERAL:
                for yaw in YAW:
                    name = f"f{furrow}_{station}_cte_{cte:+.2f}_yaw_{yaw:+.2f}"
                    sample = folder / name
                    if not sample.is_dir():
                        missing.append(name)
                        continue
                    gt = json.loads((sample / "ground_truth.json").read_text())
                    meta = json.loads((sample / "pose.json").read_text())
                    with Image.open(sample / "rgb.png") as rgb:
                        assert rgb.size == (camera["width"], camera["height"]) and rgb.mode == "RGB", sample
                        responses[cte, yaw] = {k: edge_structure(v)["edge_asymmetry"]
                                               for k, v in regions(np.asarray(rgb, dtype=np.float32)).items()}
                    scan = np.load(sample / "scan.npy", allow_pickle=False)
                    bounds = meta["scan"]
                    valid = scan[np.isfinite(scan) & (scan >= bounds["range_min"])
                                 & (scan <= bounds["range_max"])]
                    assert scan.shape == (360,) and scan.dtype == np.float32 and len(valid), sample
                    actual = meta["actual_xy_yaw"]
                    assert np.allclose(meta["requested_xy_yaw"], [x, center_y + cte, yaw]), sample
                    assert abs(gt["cte_m"] - (actual[1] - center_y)) < 1e-6, sample
                    assert abs(gt["heading_error_rad"] - actual[2]) < 1e-6, sample
                    stamps = meta["stamp_s"]
                    sync = abs(stamps["rgb"] - stamps["scan"])
                    assert sync < 0.035 and abs(stamps["odom"] - stamps["scan"]) < 0.08, sample
                    rows.append({"sample": name, "xy_error_m": math.dist(actual[:2], (x, center_y + cte)),
                                 "heading_error_rad": abs(actual[2] - yaw), "sync_s": sync,
                                 "scan_min_m": float(valid.min()), "scan_valid": len(valid),
                                 "asymmetry": responses[cte, yaw]})
            for axis, fixed_values, extremes in (("cte", YAW, LATERAL), ("yaw", LATERAL, YAW)):
                for fixed in fixed_values:
                    lo, _, hi = extremes
                    neg, pos = ((lo, fixed), (hi, fixed)) if axis == "cte" else ((fixed, lo), (fixed, hi))
                    if neg in responses and pos in responses:
                        pairs.append({"furrow": furrow, "station": station, "axis": axis, "fixed": fixed,
                                      "positive_minus_negative": {k: responses[pos][k] - responses[neg][k]
                                                                  for k in responses[pos]}})
    return {"layout": cfg["layout_id"], "camera": camera, "samples": rows, "missing": missing,
            "conditional_asymmetry": pairs}


def orchard_summary(root):
    tasks = json.loads((root / "orchard_tasks.json").read_text())["tasks"]
    summary = []
    tiles = []
    for task in tasks:
        other = next(row for row in tasks if row["name"] != task["name"])
        for path in sorted(root.glob(f"orchard_expert*/{task['name']}_*.h5")):
            with h5py.File(path) as fh:
                odom = fh["odom"][:]
                scans = fh["scan"][:]
                distance = np.linalg.norm(odom[:, 1:3] - task["goal"][:2], axis=1)
                alternate = np.linalg.norm(odom[:, 1:3] - other["goal"][:2], axis=1)
                tail = odom[:, 0] >= odom[-1, 0] - 1.0
                stopped = (np.abs(odom[:, 4]) < 0.05) & (np.abs(odom[:, 5]) < 0.08)
                own = distance < task["stop_zone"]["radius"]
                wrong = alternate < other["stop_zone"]["radius"]
                finite = scans[np.isfinite(scans) & (scans > 0)]
                summary.append({"file": str(path), "task": task["name"], "frames": len(fh["t"]),
                                "collector_status": str(fh.attrs["status"]),
                                "first_pose": odom[0, 1:4].tolist(),
                                "final_pose": odom[-1, 1:4].tolist(),
                                "final_dist_m": float(distance[-1]), "wrong_dist_m": float(alternate[-1]),
                                "scan_min_m": float(finite.min()) if len(finite) else None,
                                "right_zone_stable_1s": bool(np.all(own[tail] & stopped[tail] & ~wrong[tail])
                                                            and odom[-1, 0] - odom[tail][0, 0] >= 0.95)})
                images = fh["rgb_jpeg"]
                tiles.append((task["name"], [Image.open(io.BytesIO(images[i].tobytes())).convert("RGB")
                                              for i in (0, len(images)//2, len(images)-1)]))
    if tiles:
        sheet = Image.new("RGB", (960, 205 * len(tiles)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (name, images) in enumerate(tiles):
            for col, image in enumerate(images):
                draw.text((320*col+4, 205*row+2), f"{name} {('start', 'middle', 'finish')[col]}", fill="black")
                sheet.paste(image.resize((320, 180)), (320*col, 205*row+18))
        sheet.save(root / "orchard_expert_views.png")
    return {"zone_center_separation_m": math.dist(tasks[0]["goal"][:2], tasks[1]["goal"][:2]),
            "zone_radius_m": tasks[0]["stop_zone"]["radius"], "runs": summary}


def orchard_language_probe(root, checkpoint):
    import torch

    from vla.backbones.qwen3vl import Qwen3VLBackbone
    from vla.model_qwen import QwenVLAHead

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if config.get("use_goal", False) or config.get("arch", "mlp") != "mlp":
        raise ValueError("期望无目标坐标输入的果园 MLP")
    bb = config["backbone"]
    backbone = Qwen3VLBackbone(bb["model"], max_edge=bb["max_edge"], pooling=bb["pooling"],
                               revision=bb.get("revision"), attn=bb.get("attn", "sdpa"))
    policy = QwenVLAHead(feature_dim=bb["feature_dim"], num_waypoints=config["num_waypoints"]).cuda().eval()
    policy.load_state_dict(saved["state_dict"], strict=False)
    tasks = json.loads((root / "orchard_tasks.json").read_text())["tasks"]
    instructions = {t["name"]: t["instruction"] for t in tasks}
    instructions["neutral"] = "Navigate in the orchard."
    rows = []
    with torch.inference_mode():
        for file in sorted(root.glob("orchard_expert*/near_*_*.h5")):
            with h5py.File(file) as source:
                for index in (0, len(source["t"]) // 2):
                    rgb = source["rgb_jpeg"][index].tobytes()
                    speed = float(source["odom_at_img"][index, 3])
                    for name, instruction in instructions.items():
                        wp, stop, *_ = policy(backbone.encode(rgb, instruction)[None].cuda(),
                                              torch.zeros((1, 3), device="cuda"),
                                              torch.tensor([[speed]], device="cuda"))
                        rows.append({"file": str(file), "frame": index, "speed": speed,
                                     "prompt": name, "waypoints_xy": wp[0].tolist(),
                                     "wp_y_first3_mean": float(wp[0, :3, 1].mean()),
                                     "stop_prob": float(stop[0].sigmoid())})
    return {"checkpoint": str(checkpoint), "use_goal": False,
            "instructions": instructions, "results": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--orchard-checkpoint", type=Path)
    args = parser.parse_args()
    report = {"field": [field_summary(p) for p in sorted(args.root.glob("field_s*")) if p.is_dir()],
              "orchard": orchard_summary(args.root)}
    if args.orchard_checkpoint:
        report["orchard_language_probe"] = orchard_language_probe(args.root, args.orchard_checkpoint)
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
