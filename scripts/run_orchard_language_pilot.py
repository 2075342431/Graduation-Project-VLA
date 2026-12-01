"""Inspect paired demonstrations and fit equal-capacity task-condition controls."""

import argparse
import io
import json
import math
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

from diagnose_field_vision import require
from configs.step5_config import CAM_POS
from vla.data.episode_dataset import _interp_pose, _to_ego
from vla.data.lidar_features import episode_scan_features


PROMPTS = ("Stop beside the nearest tree on your left.",
           "Stop beside the nearest tree on your right.",
           "Navigate in the orchard.")
HORIZON = np.arange(1, 11) * 0.5


def json_save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def project_trunks(pose, camera, task, other):
    scene = json.loads(Path(task["layout_json"]).read_text())
    trees = {tree["id"]: tree for tree in scene["trees"]}
    result = {}
    for target in (task, other):
        tree = trees[target["target"]]
        forward, left = _to_ego(*pose[:3], tree["trunk_x"], tree["trunk_y"])
        forward -= CAM_POS[0]
        left -= CAM_POS[1]
        px = camera["camera_cx"] - camera["camera_fx"] * left / forward if forward > 0 else None
        result[target["name"]] = {"tree": tree["id"], "nominal_pixel_x": px,
                                  "within_horizontal_fov": bool(px is not None
                                                                and 0 <= px < camera["camera_width"])}
    return result


def read_episode(file, task, other):
    with h5py.File(file) as source:
        t = source["t"][:]
        odom = source["odom"][:]
        env = {k: source.attrs[k].item() for k in
               ("camera_fx", "camera_fy", "camera_cx", "camera_cy", "camera_width", "camera_height")}
        rgb = [row.tobytes() for row in source["rgb_jpeg"]]
        scan = source["scan"][:]
        cmd = source["cmd_at_img"][:]
        collector_status = str(source.attrs["status"])
    require(len(t) == len(scan) == len(rgb) == len(cmd) and len(t) > 10, str(file))
    require(np.all(np.diff(t) > 0) and np.all(np.diff(odom[:, 0]) > 0), str(file))
    unwrapped = np.unwrap(odom[:, 3])
    poses = np.asarray([_interp_pose(odom, unwrapped, x) for x in t])
    world_future = np.asarray([[_interp_pose(odom, unwrapped, x + d)[:2] for d in HORIZON] for x in t])
    angular = np.interp(t, odom[:, 0], odom[:, 5])
    goal = np.asarray(task["goal"][:2])
    radius = task["stop_zone"]["radius"]
    distance = np.linalg.norm(poses[:, :2] - goal, axis=1)
    tail = odom[:, 0] >= odom[-1, 0] - 1.0
    tail_pos = odom[tail, 1:3]
    terminal_ok = (odom[-1, 0] - odom[tail, 0][0] >= 0.95
                   and np.all(np.linalg.norm(tail_pos - goal, axis=1) < radius)
                   and np.all(np.linalg.norm(tail_pos - other["goal"][:2], axis=1) >= other["stop_zone"]["radius"])
                   and np.all(np.abs(odom[tail, 4]) < 0.05)
                   and np.all(np.abs(odom[tail, 5]) < 0.08))
    stopped = (distance < radius) & (np.abs(poses[:, 3]) < 0.05) & (np.abs(angular) < 0.08)
    stopped &= (np.abs(cmd[:, 0]) < 0.02) & (np.abs(cmd[:, 1]) < 0.04)
    # Teach Stop only after the final sustained stop begins.
    stop = np.logical_and.accumulate(stopped[::-1])[::-1] if terminal_ok else np.zeros(len(t), dtype=bool)
    old_stop = (distance < 0.35) | ((t + 2.0 > odom[-1, 0]) & (distance < 0.5))
    moving = np.flatnonzero((np.abs(cmd[:, 0]) >= 0.05) | (np.abs(cmd[:, 1]) >= 0.05))
    require(len(moving) > 0, f"{file} 没有运动段")
    finite_scan = scan[np.isfinite(scan) & (scan > 0)]
    return {"file": str(file), "task": task["name"], "rgb": rgb, "scan": scan,
            "t": t, "odom": odom, "poses": poses, "future": world_future,
            "stop": stop, "motion_start": int(moving[0]), "camera": env,
            "summary": {"collector_status": collector_status, "frames": len(t),
                        "first_pose": poses[0, :3].tolist(), "final_pose": odom[-1, 1:4].tolist(),
                        "first_frame_target_projections": project_trunks(poses[0], env, task, other),
                        "final_distance_m": float(np.linalg.norm(odom[-1, 1:3] - goal)),
                        "wrong_target_distance_m": float(np.linalg.norm(odom[-1, 1:3] - other["goal"][:2])),
                        "closest_scan_return_m": float(finite_scan.min()) if len(finite_scan) else None,
                        "valid_scan_frames": int(np.any(np.isfinite(scan) & (scan > 0), axis=1).sum()),
                        "first_scan_valid_beams": int((np.isfinite(scan[0]) & (scan[0] > 0)).sum()),
                        "stable_stop_in_target_1s": bool(terminal_ok),
                        "stop_positive_frames": int(stop.sum()), "legacy_stop_positive_frames": int(old_stop.sum()),
                        "legacy_stop_positive_without_terminal_stop": int((old_stop & ~stop).sum()),
                        "terminal_stop_time_s": float(t[np.argmax(stop)] - t[0]) if stop.any() else None}}


def ego_waypoints(pose, world):
    x, y, yaw, _ = pose
    return np.asarray([_to_ego(x, y, yaw, px, py) for px, py in world], dtype=np.float32)


def decode(data):
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def compare_pair(left, right):
    if left["camera"] != right["camera"]:
        raise ValueError("同对相机内参不一致")
    start_a, start_b = left["poses"][0], right["poses"][0]
    scan_a, scan_b = left["scan"][0], right["scan"][0]
    scanned = np.isfinite(scan_a) & np.isfinite(scan_b) & (scan_a > 0) & (scan_b > 0)
    t_a = left["t"] - left["t"][left["motion_start"]]
    t_b = right["t"] - right["t"][right["motion_start"]]
    matches = np.abs(t_a[:, None] - t_b[None]).argmin(axis=1)
    near_time = np.abs(t_a - t_b[matches]) < 0.085
    dist = np.linalg.norm(left["poses"][:, :2] - right["poses"][matches, :2], axis=1)
    delta_yaw = left["poses"][:, 2] - right["poses"][matches, 2]
    native = []
    matched = []
    key = []
    first_paired_scan = None
    branch = np.flatnonzero((dist[:-2] >= 0.10) & (dist[1:-1] >= 0.10) & (dist[2:] >= 0.10)
                            & (t_a[:-2] >= 0) & near_time[:-2] & near_time[1:-1] & near_time[2:])
    first_different = None
    viable = []
    for i, j in enumerate(matches):
        if not near_time[i]:
            continue
        common = (np.isfinite(left["scan"][i]) & np.isfinite(right["scan"][j])
                  & (left["scan"][i] > 0) & (right["scan"][j] > 0))
        if first_paired_scan is None and common.any():
            first_paired_scan = {"left_frame": i, "right_frame": int(j),
                                 "valid_beams": int(common.sum()),
                                 "mae_m": float(np.abs(left["scan"][i, common] - right["scan"][j, common]).mean())}
        anchor_pose = left["poses"][i]
        waypoints = np.stack([ego_waypoints(anchor_pose, left["future"][i]),
                              ego_waypoints(anchor_pose, right["future"][j])])
        gaps = np.abs(waypoints[0, :, 1] - waypoints[1, :, 1])
        if first_different is None and np.max(gaps) >= 0.12:
            first_different = {"time_from_motion_s": float(t_a[i]), "frame": i,
                               "anchor_xy": anchor_pose[:2].tolist(),
                               "first_different_waypoint": int(np.flatnonzero(gaps >= 0.12)[0]) + 1,
                               "max_lateral_difference_m": float(gaps.max())}
        # Make the observation literally identical in both supervised tasks.
        aligned = dist[i] <= 0.10 and abs(delta_yaw[i]) <= 0.12
        if aligned:
            viable.append(i)
        decisive = aligned and waypoints[0, -5:, 1].mean() > 0.045 and waypoints[1, -5:, 1].mean() < -0.045
        if decisive and (np.isfinite(left["scan"][i]) & (left["scan"][i] > 0)).any():
            key.append(i)
            if len(key) % 2 == 1:
                matched.append((left, i, waypoints))
    for side, episode in enumerate((left, right)):
        for i in range(len(episode["t"])):
            if i % 3 == 0 or (episode["stop"][i] and i % 2 == 0):
                native.append((episode, i, side, ego_waypoints(episode["poses"][i], episode["future"][i])))
    first_branch = int(branch[0]) if len(branch) else None
    stats = {"first_xy_diff_m": float(np.linalg.norm(start_a[:2] - start_b[:2])),
             "first_yaw_diff_rad": abs(float(start_a[2] - start_b[2])),
             "first_rgb_mae_u8": float(np.abs(decode(left["rgb"][0]) - decode(right["rgb"][0])).mean()),
             "first_scan_mae_m": float(np.abs(scan_a[scanned] - scan_b[scanned]).mean()) if scanned.any() else None,
             "first_scan_common_valid_beams": int(scanned.sum()),
             "first_scan_valid_count_mismatch": int((np.isfinite(scan_a) != np.isfinite(scan_b)).sum()),
             "first_time_matched_valid_scan": first_paired_scan,
             "trajectory_divergence": ({"time_from_motion_s": float(t_a[first_branch]),
                                        "xy": left["poses"][first_branch, :2].tolist(),
                                        "separation_m": float(dist[first_branch])} if first_branch is not None else None),
             "first_label_divergence": first_different,
             "time_matched_frames": int(near_time.sum()), "pose_matched_frames": len(viable),
             "decision_frames": len(key), "train_identical_anchors": len(matched)}
    return stats, native, matched


def prepare(root):
    tasks = json.loads((root / "tasks.json").read_text())["tasks"]
    groups = {}
    for task in tasks:
        pair, side = task["name"].rsplit("_", 1)
        groups.setdefault(pair, {})[side] = task
    audits, native, matched, episodes = {}, [], [], []
    for pair, sides in sorted(groups.items()):
        left, right = sides["left"], sides["right"]
        pair_episodes = []
        for task, other in ((left, right), (right, left)):
            files = sorted(root.glob(f"episodes*/{task['name']}_*.h5"))
            successful = []
            attempts = []
            for file in files:
                episode = read_episode(file, task, other)
                attempts.append({"file": str(file), **episode["summary"]})
                if episode["summary"]["stable_stop_in_target_1s"] and episode["stop"].sum() >= 4:
                    successful.append(episode)
            audits.setdefault(pair, {})[task["name"]] = attempts
            if successful:
                pair_episodes.append(successful[-1])
        if len(pair_episodes) == 2:
            stats, samples, anchors = compare_pair(*pair_episodes)
            audits[pair]["paired_metrics"] = stats
            native.extend(samples)
            matched.extend(anchors)
            episodes.extend(pair_episodes)
    return audits, native, matched, episodes


def previews(path, episodes):
    sheet = Image.new("RGB", (960, len(episodes)*200), "white")
    draw = ImageDraw.Draw(sheet)
    for row, episode in enumerate(episodes):
        for col, i in enumerate((0, len(episode["rgb"])//2, len(episode["rgb"])-1)):
            draw.text((320*col + 3, 200*row + 2), f"{episode['task']} {('start','middle','finish')[col]}",
                      fill="black")
            with Image.open(io.BytesIO(episode["rgb"][i])) as image:
                sheet.paste(image.resize((320, 180)), (320*col, 200*row + 16))
            if col == 0:
                for name, projection in episode["summary"]["first_frame_target_projections"].items():
                    if projection["within_horizontal_fov"]:
                        x = int(projection["nominal_pixel_x"] * 320 / episode["camera"]["camera_width"])
                        y = 200*row + 105
                        draw.line((x, y - 8, x, y + 8), fill="yellow", width=2)
                        draw.text((max(0, min(x - 10, 285)), y + 9), name.rsplit("_", 1)[-1], fill="yellow")
    sheet.save(path)


def fit(native, matched, episodes, args):
    import torch
    from torch import nn
    from vla.backbones.qwen3vl import Qwen3VLBackbone

    require(len(matched) >= 3, "缺少有效分叉前的成对监督")
    backbone = Qwen3VLBackbone()
    features = {}

    def observation(episode, frame):
        key = (episode["file"], frame)
        if key not in features:
            rgb = episode["rgb"][frame]
            neutral = backbone.encode(rgb, PROMPTS[2])
            language = torch.stack([backbone.encode(rgb, prompt) - neutral for prompt in PROMPTS[:2]])
            geom = episode_scan_features(episode["scan"][frame])
            speed = episode["poses"][frame, 3]
            features[key] = (neutral, language, torch.tensor([*geom, speed], dtype=torch.float32))
            if len(features) % 60 == 0:
                print(f"已编码 {len(features)} 张独立观测", flush=True)
        return features[key]

    rows = [(observation(ep, i), side, wp, float(ep["stop"][i])) for ep, i, side, wp in native]
    counterfactual = [(observation(ep, i), wp, ep["task"], i) for ep, i, wp in matched]
    for obs, wp, _, _ in counterfactual:
        rows.extend((obs, side, wp[side], 0.0) for side in (0, 1))
    finals = [(observation(ep, len(ep["rgb"])-1), ep["task"], int(ep["task"].endswith("_right")))
              for ep in episodes]
    del backbone
    print(f"特征提取 {len(features)} 张，训练监督 {len(rows)} 条", flush=True)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Linear(2048, 64)
            self.condition = nn.Linear(2048, 64)
            self.fuse = nn.Sequential(nn.Linear(168, 128), nn.GELU(), nn.Linear(128, 128),
                                      nn.GELU(), nn.Linear(128, 21))

        def forward(self, visual, geometry, condition):
            return self.fuse(torch.cat((self.visual(visual), self.condition(condition), geometry), dim=-1))

    def tensors(observations, sides, group):
        visual, language, geometry = [torch.stack(x).cuda() for x in zip(*observations)]
        visual = nn.functional.normalize(visual, dim=-1) * math.sqrt(2048)
        if group == "task_id":
            condition = torch.zeros_like(visual)
            condition[torch.arange(len(sides), device="cuda"), sides] = math.sqrt(2048)
        elif group == "language":
            cond = language[torch.arange(len(sides), device="cuda"), sides]
            condition = nn.functional.normalize(cond, dim=-1) * math.sqrt(2048)
        else:
            condition = torch.zeros_like(visual)
        return visual, geometry, condition

    obs, side, wp, stop = zip(*rows)
    sides = torch.tensor(side, device="cuda")
    targets_wp = torch.tensor(np.asarray(wp), device="cuda").flatten(1)
    targets_stop = torch.tensor(stop, device="cuda")
    require(0 < targets_stop.sum() < len(targets_stop), "训练数据缺少 Stop 或 Continue 标签")
    positive_weight = (1 - targets_stop.mean()) / targets_stop.mean()
    results = {}
    for group in ("neutral", "task_id", "language"):
        arrays = tensors(obs, sides, group)
        results[group] = {}
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            shuffle = torch.Generator().manual_seed(seed)
            model = Head().cuda()
            optim = torch.optim.AdamW(model.parameters(), lr=0.001)
            for _ in range(args.epochs):
                for indices in torch.randperm(len(rows), generator=shuffle).split(48):
                    output = model(*(v[indices] for v in arrays))
                    wloss = nn.functional.smooth_l1_loss(output[:, :20] / 0.25, targets_wp[indices] / 0.25)
                    sloss = nn.functional.binary_cross_entropy_with_logits(output[:, 20],
                                                                           targets_stop[indices],
                                                                           pos_weight=positive_weight)
                    optim.zero_grad(set_to_none=True)
                    (wloss + 0.25 * sloss).backward()
                    optim.step()
            with torch.inference_mode():
                predict = model(*arrays)
                probes, stop_checks = [], []
                for ob, label, name, frame in counterfactual:
                    out = model(*tensors([ob, ob], torch.arange(2, device="cuda"), group))
                    lateral = out[:, :20].reshape(2, 10, 2)[:, -5:, 1].mean(dim=1)
                    probes.append({"task_source": name, "frame": frame,
                                   "label_y_m": label[:, -5:, 1].mean(axis=1).tolist(),
                                   "prediction_y_m": lateral.tolist(),
                                   "stop_probability": out[:, 20].sigmoid().tolist()})
                for ob, name, actual in finals:
                    out = model(*tensors([ob, ob], torch.arange(2, device="cuda"), group))
                    stop_checks.append({"source_task": name, "matching_side": actual,
                                        "stop_probability": out[:, 20].sigmoid().tolist()})
                pred_stop = predict[:, 20] > 0
                single = {"training_waypoint_MAE_m": float((predict[:, :20] - targets_wp).abs().mean()),
                          "training_stop_BCE": float(nn.functional.binary_cross_entropy_with_logits(
                              predict[:, 20], targets_stop)),
                          "training_stop_recall": float(pred_stop[targets_stop == 1].float().mean()),
                          "training_continue_recall": float((~pred_stop[targets_stop == 0]).float().mean()),
                          "both_lateral_signs_correct": sum(x["prediction_y_m"][0] > 0 > x["prediction_y_m"][1]
                                                           for x in probes) / len(probes),
                          "mean_left_minus_right_m": float(np.mean([x["prediction_y_m"][0] - x["prediction_y_m"][1]
                                                                   for x in probes])),
                          "counterfactual": probes, "terminal_same_observation": stop_checks}
                results[group][str(seed)] = single
            print(group, seed, {k: v for k, v in single.items() if isinstance(v, float)}, flush=True)
    return {"paired_train_anchors": len(matched), "native_train_rows": len(native),
            "train_stop_positive": int(targets_stop.sum()), "unique_observations": len(features),
            "head_parameters": sum(p.numel() for p in Head().parameters()),
            "prompts": PROMPTS, "epochs": args.epochs, "group_results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    audit, native, matched, episodes = prepare(args.root)
    if episodes:
        previews(args.out.with_suffix(".png"), episodes)
    result = {"pairs": audit, "complete_pairs": len(episodes) // 2}
    if not args.audit_only:
        require(len(episodes) >= 6, "少于三对通过停稳复核的专家示范")
        result["in_sample_fit"] = fit(native, matched, episodes, args)
    json_save(args.out, result)


if __name__ == "__main__":
    main()
