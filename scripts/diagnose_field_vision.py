"""Reproduce static field checks and episode-disjoint visual probes."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


LAYOUTS = {"field_s000": "field_s000_live", "field_s101": "field_s101"}
STATIONS = ("entry", "middle", "headland")
OFFSETS = {"center": (0, 0), "left": (0.2, 0), "right": (-0.2, 0),
           "yaw_left": (0, 0.12), "yaw_right": (0, -0.12)}
FILES = ("rgb.png", "scan.npy", "pose.json", "ground_truth.json")


def load_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(prediction, target, threshold):
    error = prediction - target
    nonzero = np.abs(target) > threshold
    pearson = (float(np.corrcoef(prediction, target)[0, 1])
               if np.ptp(prediction) > 0 and np.ptp(target) > 0 else None)
    return {
        "n": len(target), "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))), "pearson": pearson,
        "direction_threshold": threshold, "direction_n": int(nonzero.sum()),
        "direction_negative_n": int((target < -threshold).sum()),
        "direction_positive_n": int((target > threshold).sum()),
        "direction_accuracy": (float(np.mean(np.sign(prediction[nonzero])
                                              == np.sign(target[nonzero])))
                               if nonzero.any() else None),
        "above_threshold_mae": (float(np.abs(error[nonzero]).mean())
                                if nonzero.any() else None),
    }


def regions(rgb):
    middle = len(rgb) // 2
    return {"full": rgb, "upper": rgb[:middle], "lower": rgb[middle:]}


def edge_structure(rgb):
    """Horizontal color-gradient proxies. The peaks need not be ridge edges."""
    w = rgb.shape[1]
    gradient = np.abs(rgb[:, 2:] - rgb[:, :-2]).mean(axis=(0, 2))
    smooth = np.convolve(gradient, np.ones(15) / 15, mode="same")
    left = slice(round(w * 0.15), round(w * 0.49))
    right = slice(round(w * 0.51), round(w * 0.85))
    lx = left.start + int(np.argmax(smooth[left])) + 1
    rx = right.start + int(np.argmax(smooth[right])) + 1
    left_energy, right_energy = gradient[left].mean(), gradient[right].mean()
    return {
        "left_edge_x_px": lx, "right_edge_x_px": rx,
        "edge_midpoint_x_px": (lx + rx) / 2,
        "edge_asymmetry": float((right_energy - left_energy)
                                / max(1e-9, right_energy + left_energy)),
        "edge_peak_strength": [float(smooth[lx - 1]), float(smooth[rx - 1])],
    }


def static_report(root):
    rows, hashes, scenes = [], {}, {}
    for layout, folder in LAYOUTS.items():
        base = root / folder
        config = base / "scene_config.json"
        scene = load_json(config)
        require(scene["layout_id"] == layout and scene["family"] == "field", str(config))
        hashes[str(config.relative_to(root))] = hashlib.sha256(config.read_bytes()).hexdigest()
        log = (root / "field_s101_bridge.log" if layout == "field_s101"
               else Path("logs/bridge_live_field_s000.log"))
        lighting = "noon"
        with log.open(errors="replace") as handle:
            require(any("[bridge] lighting noon:" in line for line in handle),
                    f"{layout} 光照日志未确认")
        scenes[layout] = {"configured_lighting": scene["lighting_id"],
                          "capture_lighting": lighting, "lighting_log": str(log),
                          "furrow_width": scene["params"]["furrow_width"]}
        expected = {f"{station}_{kind}" for station in STATIONS for kind in OFFSETS}
        require({p.name for p in base.iterdir() if p.is_dir()} == expected, f"{layout} 样本矩阵不完整")
        y = scene["furrows"][0]["y"]
        ridge = scene["ridges"][0]
        start, end = ridge["x0"], ridge["x1"]
        xs = (start + 0.5, (start + end) / 2, end - 0.5)
        for station, x in zip(STATIONS, xs):
            with Image.open(base / f"{station}_center" / "rgb.png") as image:
                reference = regions(np.asarray(image, dtype=np.float32))
            for kind, (dy, yaw) in OFFSETS.items():
                sample = base / f"{station}_{kind}"
                for name in FILES:
                    item = sample / name
                    hashes[str(item.relative_to(root))] = hashlib.sha256(item.read_bytes()).hexdigest()
                with Image.open(sample / "rgb.png") as image:
                    require(image.mode == "RGB" and image.size == (640, 360), str(sample))
                    rgb = np.asarray(image, dtype=np.float32)
                scan = np.load(sample / "scan.npy", allow_pickle=False)
                info = load_json(sample / "pose.json")
                gt = load_json(sample / "ground_truth.json")
                limits = info["scan"]
                valid = np.isfinite(scan) & (scan >= limits["range_min"]) & (scan <= limits["range_max"])
                require(scan.shape == (360,) and scan.dtype == np.float32 and valid.any()
                        and not np.isnan(scan).any() and not np.isneginf(scan).any(), str(sample))
                requested, actual = info["requested_xy_yaw"], info["actual_xy_yaw"]
                require(np.allclose(requested, (x, y + dy, yaw), rtol=0, atol=1e-6), str(sample))
                require(np.all(np.isfinite(actual + [info["z"]] + info["quaternion_xyzw"])), str(sample))
                quaternion = info["quaternion_xyzw"]
                qx, qy, qz, qw = quaternion
                q_yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy*qy + qz*qz))
                require(math.isclose(np.linalg.norm(quaternion), 1, abs_tol=1e-5)
                        and abs(q_yaw - actual[2]) < 1e-6, str(sample))
                xy_error = math.dist(actual[:2], requested[:2])
                yaw_error = abs(math.remainder(actual[2] - yaw, math.tau))
                stamps = info["stamp_s"]
                rgb_scan = abs(stamps["rgb"] - stamps["scan"])
                odom_scan = abs(stamps["odom"] - stamps["scan"])
                require(rgb_scan < 0.035 and odom_scan < 0.08
                        and xy_error < 0.025 and yaw_error < 0.035, str(sample))
                require(abs(gt["cte_m"] - (actual[1] - y)) < 1e-8
                        and abs(gt["heading_error_rad"] - actual[2]) < 1e-8, str(sample))
                response = {}
                for region, pixels in regions(rgb).items():
                    response[region] = {
                        "pixel_mae": float(np.abs(pixels - reference[region]).mean()),
                        **edge_structure(pixels),
                    }
                rows.append({"layout": layout, "station": station, "condition": kind, **gt,
                             "xy_error_m": xy_error, "yaw_error_rad": yaw_error,
                             "rgb_scan_dt_s": rgb_scan, "odom_scan_dt_s": odom_scan,
                             "valid_scan_count": int(valid.sum()), "regions": response})
    pairs = []
    for layout in LAYOUTS:
        for station in STATIONS:
            group = {r["condition"]: r["regions"] for r in rows
                     if r["layout"] == layout and r["station"] == station}
            for axis, pos, neg in (("cte", "left", "right"), ("heading", "yaw_left", "yaw_right")):
                for region in group["center"]:
                    plus, minus, center = (group[c][region] for c in (pos, neg, "center"))
                    pair = {"layout": layout, "station": station, "axis": axis, "region": region,
                            "pixel_mae": (plus["pixel_mae"] + minus["pixel_mae"]) / 2}
                    for key in ("left_edge_x_px", "right_edge_x_px", "edge_midpoint_x_px", "edge_asymmetry"):
                        pair[key] = {"positive_minus_center": plus[key] - center[key],
                                     "negative_minus_center": minus[key] - center[key],
                                     "positive_minus_negative": plus[key] - minus[key]}
                    pairs.append(pair)
    return {"scenes": scenes, "samples": rows, "paired_responses": pairs, "sha256": hashes}


def run_probes(args):
    import h5py
    import torch
    from torch.nn import functional as F

    from probe_features import Probe as FeatureProbe
    from probe_rgb import Probe as RGBProbe, RGBOnly
    from vla.data.episode_dataset import filter_success, list_episodes
    from vla.data.feature_dataset import FeatureEpisodeDataset

    roots = ("data/episodes/field_v2", "data/episodes/coverage_v1")
    cache = Path("data/vlm_features/qwen3vl2b_spatial_v2")
    cache_roots = f"{cache},{cache / 'coverage_v1'}"
    manifests = [path / "manifest.json" for path in (cache, cache / "coverage_v1")]
    groups = {layout: [] for layout in ("field_s000", "field_s100", "field_s101")}
    for root, manifest_path in zip(roots, manifests):
        manifest = load_json(manifest_path)["files"]
        for episode in filter_success(list_episodes(root)):
            key = str(Path(episode).relative_to(root))
            entry = manifest[key]
            require(Path(entry["source"]).resolve() == Path(episode).resolve(), episode)
            require(entry["pooling"] == "spatial" and entry["num_tokens"] == 65
                    and entry["max_edge"] == 448, episode)
            with (h5py.File(episode, "r") as f,
                  h5py.File(manifest_path.parent / entry["file"], "r") as cached):
                require(np.array_equal(f["t"][:], cached["t"][:]), f"{episode} 时间戳不匹配")
                layout = f.attrs["layout_id"]
            groups[layout].append(episode)
    datasets = {}
    for layout, episodes in groups.items():
        rgb = RGBOnly(episodes)
        feat = FeatureEpisodeDataset(episodes, cache_roots, ",".join(roots), train=False)
        require(len(rgb) == len(feat), layout)
        count = 0
        images, features, labels = [], [], []
        for index, (ep, frame, *_) in enumerate(rgb.ds.samples):
            require((ep, frame) == feat.samples[index][:2]
                    and rgb.ds.episodes[ep]["path"] == feat.episodes[ep]["path"], layout)
            if frame % args.stride:
                continue
            image, tokens = rgb[index], feat[index]
            label = torch.stack([image["cte"], image["heading"]])
            if not torch.isfinite(label).all():
                continue
            require(torch.equal(label, torch.stack([tokens["cte"], tokens["heading"]])), layout)
            images.append(image["image"].to(torch.float16))
            features.append(tokens["feature"].to(torch.float16))
            labels.append(label)
            count += 1
        datasets[layout] = (torch.stack(images), torch.stack(features), torch.stack(labels))
        print(f"{layout}: {len(episodes)} episodes, {count} frames", flush=True)

    views = ("rgb_full", "rgb_near", "rgb_far", "vlm_global", "vlm_spatial")
    device = torch.device(args.device)

    def inputs(view, arrays, indices):
        images, feature, _ = arrays
        if view == "vlm_global":
            return feature[indices, -1].to(device, dtype=torch.float32)
        if view == "vlm_spatial":
            return feature[indices].to(device, dtype=torch.float32)
        x = images[indices].to(device, dtype=torch.float32)
        if view == "rgb_near":
            return x[:, :, x.shape[2] // 2:]
        if view == "rgb_far":
            return x[:, :, :x.shape[2] // 2]
        return x

    def score(pred, target):
        return {name: metrics(pred[:, i], target[:, i], cutoff)
                for i, (name, cutoff) in enumerate((("cte", 0.02), ("heading", 0.02)))}

    train = datasets["field_s000"]
    tests = {key: val for key, val in datasets.items() if key != "field_s000"}
    if args.static_root:
        tests.update(static_probe_inputs(args.static_root, device))
    median = np.median(train[2].numpy(), axis=0)
    results = {}
    for key, val in tests.items():
        target = val[2].numpy()
        results[key] = {"zero": score(np.zeros_like(target), target),
                        "train_median": score(np.broadcast_to(median, target.shape), target)}
    for seed in args.seeds:
        for view in views:
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = (FeatureProbe(1 if view == "vlm_global" else 65, 2048)
                     if view.startswith("vlm") else RGBProbe()).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(args.epochs):
                for indices in torch.randperm(len(train[2]), generator=generator).split(args.batch):
                    y = train[2][indices].to(device)
                    weight = 1.0 + 3.0 * torch.clamp(y.abs() / 0.2, 0, 1).max(-1).values
                    error = F.smooth_l1_loss(model(inputs(view, train, indices)) / 0.25,
                                             y / 0.25, beta=0.05, reduction="none")
                    loss = (error.mean(-1) * weight).sum() / weight.sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.inference_mode():
                for layout, test in tests.items():
                    pred = torch.cat([model(inputs(view, test, ids)).cpu()
                                      for ids in torch.arange(len(test[2])).split(args.batch)])
                    scored = score(pred.numpy(), test[2].numpy())
                    results[layout].setdefault(view, {})[str(seed)] = scored
                    print(layout, seed, view, scored, flush=True)
    return {"settings": vars(args) | {"out": str(args.out), "static_root": str(args.static_root)},
            "episode_paths": groups, "training_layout": "field_s000", "test_sets": list(tests),
            "torch_version": torch.__version__, "train_median": median.tolist(),
            "feature_manifest_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in manifests},
            "results": results}


def static_probe_inputs(root, device):
    import cv2
    import torch

    from vla.backbones.qwen3vl import Qwen3VLBackbone
    from vla.data.episode_dataset import IMG_H, IMG_W, IMAGENET_MEAN, IMAGENET_STD

    backbone = Qwen3VLBackbone(pooling="spatial", max_edge=448, pool_grid=8, device=device)
    instruction = "Follow the current furrow straight ahead and stop at the headland."
    tests = {}
    for layout, folder in LAYOUTS.items():
        images, features, labels = [], [], []
        for station in STATIONS:
            for kind in OFFSETS:
                sample = root / folder / f"{station}_{kind}"
                with Image.open(sample / "rgb.png") as source:
                    rgb = cv2.resize(np.asarray(source), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
                rgb = (rgb.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
                images.append(torch.from_numpy(rgb.transpose(2, 0, 1)).half())
                features.append(backbone.encode(sample / "rgb.png", instruction).half())
                gt = load_json(sample / "ground_truth.json")
                labels.append((gt["cte_m"], gt["heading_error_rad"]))
        tests[f"{layout}_static"] = (torch.stack(images), torch.stack(features),
                                    torch.tensor(labels, dtype=torch.float32))
    del backbone
    return tests


def action_report(args):
    import torch

    from vla.backbones.qwen3vl import Qwen3VLBackbone, load_image
    from vla.data.lidar_features import scan_geometry
    from vla.model_qwen import QwenGeomFusionHead

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    bb = config["backbone"]
    require(config["arch"] == "geomfusion" and not config["use_goal"], "期望无目标坐标几何融合模型")
    backbone = Qwen3VLBackbone(bb["model"], max_edge=bb["max_edge"], pooling=bb["pooling"],
                               pool_grid=bb["pool_grid"], revision=bb["revision"],
                               attn=bb["attn"], device=device)
    head = QwenGeomFusionHead(feature_dim=bb["feature_dim"], num_tokens=config["num_tokens"],
                              num_waypoints=config["num_waypoints"], pool_grid=bb["pool_grid"],
                              lidar_dim=config["lidar_dim"]).to(device).eval()
    head.load_state_dict(ckpt["state_dict"])
    instruction = "Follow the current furrow straight ahead and stop at the headland."
    reference_image = args.root / LAYOUTS["field_s000"] / "entry_center" / "rgb.png"
    inputs = backbone.processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": load_image(reference_image, bb["max_edge"])},
                                       {"type": "text", "text": instruction}]}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    ids = inputs["input_ids"][0]
    tokenizer = backbone.processor.tokenizer
    model_config = backbone.model.config
    grid = inputs["image_grid_thw"][0].tolist()
    merge = model_config.vision_config.spatial_merge_size
    info = {
        "hidden_size": model_config.text_config.hidden_size,
        "decoder_layers": model_config.text_config.num_hidden_layers,
        "last_prompt_token_id": int(ids[-1]),
        "last_prompt_token_decoded": tokenizer.decode([int(ids[-1])]),
        "prompt_tail_tokens": tokenizer.convert_ids_to_tokens(ids[-5:].tolist()),
        "image_token_id": model_config.image_token_id,
        "raw_vision_grid_thw": grid,
        "merged_token_grid_hw": [grid[1] // merge, grid[2] // merge],
        "actual_image_token_count": int((ids == model_config.image_token_id).sum()),
        "output_shape": [backbone.num_tokens, backbone.feature_dim],
    }
    goal = torch.zeros((1, 3), device=device)
    speed = torch.tensor([[args.speed]], device=device)
    rows = []
    with torch.inference_mode():
        for layout, folder in LAYOUTS.items():
            for station in STATIONS:
                features, scans = {}, {}
                for kind in OFFSETS:
                    path = args.root / folder / f"{station}_{kind}"
                    features[kind] = backbone.encode(path / "rgb.png", instruction)[None].to(device)
                    scan = load_json(path / "pose.json")["scan"]
                    scans[kind] = torch.as_tensor(
                        scan_geometry(np.load(path / "scan.npy", allow_pickle=False),
                                      scan["angle_min"], scan["angle_increment"]), device=device)[None]
                for kind in OFFSETS:
                    conditions = {"both": (kind, kind), "rgb_only_changes": (kind, "center"),
                                  "scan_only_changes": ("center", kind)}
                    for condition, (rgb_kind, scan_kind) in conditions.items():
                        wp, stop, _, cte, heading, residual = head(
                            features[rgb_kind], goal, speed, lidar=scans[scan_kind], return_aux=True)
                        rows.append({"layout": layout, "station": station, "sample": kind, "input": condition,
                                     "waypoints_xy": wp[0].cpu().tolist(),
                                     "waypoints_y_first3_mean": float(wp[0, :3, 1].mean()),
                                     "lidar_residual_y_first3_mean": float(residual[0, :3, 1].mean()),
                                     "stop_probability": float(stop.sigmoid()[0]),
                                     "lidar_geom_cte_m": float(cte[0]), "lidar_geom_heading_rad": float(heading[0])})
                print(f"{layout} {station}: 输入交换完成", flush=True)
    return {"checkpoint": str(args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "config": config, "instruction": instruction, "speed_m_s": args.speed,
            "tokens": info, "results": rows}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    static = commands.add_parser("static")
    static.add_argument("--root", type=Path, required=True)
    probes = commands.add_parser("probes")
    probes.add_argument("--stride", type=int, default=4)
    probes.add_argument("--epochs", type=int, default=15)
    probes.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    probes.add_argument("--batch", type=int, default=64)
    probes.add_argument("--device", default="cuda")
    probes.add_argument("--static-root", type=Path,
                        help="可选，静态样本仅加入测试，不参与拟合")
    action = commands.add_parser("actions")
    action.add_argument("--root", type=Path, required=True)
    action.add_argument("--checkpoint", type=Path, default=Path("runs/vla_qwen_cov_geom/best.pt"))
    action.add_argument("--speed", type=float, default=0.4)
    action.add_argument("--device", default="cuda:0")
    for command in (static, probes, action):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "static":
        report = static_report(args.root)
    elif args.mode == "probes":
        report = run_probes(args)
    else:
        report = action_report(args)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
