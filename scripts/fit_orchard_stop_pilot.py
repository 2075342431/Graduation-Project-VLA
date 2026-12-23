"""Fit terminal-command and task-conditioned stop supervision for the orchard pilot."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from orchard_condition_head import Head, tensors
from run_orchard_language_pilot import ego_waypoints, json_save, prepare, read_episode
from vla.backbones.qwen3vl import Qwen3VLBackbone
from vla.data.lidar_features import episode_scan_features
from run_orchard_language_pilot import HORIZON


PROMPTS = ("At the aisle entrance, select the nearest tree on the left when facing down the aisle. Stop beside that tree.",
           "At the aisle entrance, select the nearest tree on the right when facing down the aisle. Stop beside that tree.",
           "Navigate in the orchard.")
GROUPS = ("neutral", "task_id", "language")


def side(name):
    return int(name.endswith("right"))


def tracked_point(wp, lookahead=0.7):
    pts = np.vstack([[0, 0], wp])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if distance[-1] <= lookahead:
        return pts[-1], 10.0
    j = int(np.searchsorted(distance, lookahead))
    fraction = (lookahead - distance[j - 1]) / max(distance[j] - distance[j - 1], 1e-6)
    return pts[j - 1] + fraction * (pts[j] - pts[j - 1]), j - 1 + fraction


def observation(backbone, rgb, scan, speed):
    neutral = backbone.encode(rgb, PROMPTS[2])
    semantic = torch.stack([backbone.encode(rgb, prompt) - neutral for prompt in PROMPTS[:2]])
    return neutral, semantic, torch.tensor([*episode_scan_features(scan), speed], dtype=torch.float32)


def braking_labels(ep, task):
    with h5py.File(ep["file"]) as source:
        cmd = source["cmd_at_img"][:]
    distance = np.linalg.norm(ep["poses"][:, :2] - task["goal"][:2], axis=1)
    zero_command = (np.abs(cmd[:, 0]) < 0.02) & (np.abs(cmd[:, 1]) < 0.04)
    latched = np.logical_and.accumulate((zero_command & (distance < task["stop_zone"]["radius"]))[::-1])[::-1]
    ep["brake"] = latched if ep["summary"]["stable_stop_in_target_1s"] else np.zeros(len(distance), dtype=bool)
    ep["other_zone"] = task["alternate"]["stop_zone"]
    onset = np.flatnonzero(ep["brake"])
    settled = np.flatnonzero(ep["stop"])
    return {"file": ep["file"], "brake_labels": int(ep["brake"].sum()),
            "settled_labels": int(ep["stop"].sum()),
            "brake_before_settled_frames": int((ep["brake"] & ~ep["stop"]).sum()),
            "brake_to_settled_s": float(ep["t"][settled[0]] - ep["t"][onset[0]]) if len(onset) and len(settled) else None,
            "speed_at_first_brake_label_m_s": float(ep["poses"][onset[0], 3]) if len(onset) else None}


def dynamic_supervision(root, hard_negatives=False):
    rows, audits = [], []
    if root is None:
        return rows, audits
    for path in sorted(root.glob("*.h5")):
        with h5py.File(path, "r") as file:
            summary = json.loads(file.attrs["summary"])
            audit = {"source": str(path), "quality_ok": bool(summary.get("quality_ok")),
                     "expert_rows": 0, "waypoint_rows": 0, "stop_positive": 0, "samples": []}
            audits.append(audit)
            if not audit["quality_ok"]:
                continue
            ticks = [json.loads(s) for s in file["ticks"].asstr()[:]]
            split = summary["handoff_index"]
            expert = ticks[split:]
            if not expert or any(row["owner"] != "expert" for row in expert):
                raise ValueError(f"{path}: 专家区间含其他控制来源")
            times = np.array([row["sim_s"] for row in expert])
            if np.any(np.diff(times) <= 0) or any(row["stop_reason"] == "safety_scan" for row in expert):
                raise ValueError(f"{path}: 专家区间无效")
            positions = np.array([row["pose_xy_yaw"] for row in expert])
            braking = np.array([row["expert_brake"] for row in expert])
            onset = int(np.flatnonzero(braking)[0])
            config = json.loads(file.attrs["task_config"])
            if hard_negatives and (not onset or (expert[0]["stop_probability"] or 0) < .5):
                audit["excluded"] = "接管点缺少策略 Stop 分歧或专家继续动作"
                continue
            # Keep the handoff and the brake onset. Downsample the approach and settled tail.
            chosen = (range(onset) if hard_negatives else
                      sorted(set(range(0, onset, 2)) | set(range(onset, min(onset+15, len(expert)), 2)) | {0, onset}))
            ep = {"file": str(path), "task": summary["task"], "rgb": [], "scan": [], "poses": []}
            for i in chosen:
                if i > onset and times[i]-times[onset] > 1.4:
                    continue
                xy_yaw = (*positions[i], expert[i]["vx_vy_w"][0])
                furthest = times[i]+HORIZON[-1]
                wp = None
                if furthest <= times[-1]+1e-8:
                    future = np.column_stack([np.interp(times[i]+HORIZON, times, positions[:, axis])
                                              for axis in (0, 1)])
                    wp = ego_waypoints(xy_yaw, future)
                index = len(ep["rgb"])
                ep["rgb"].append(Image.fromarray(file["rgb"][i+split]))
                ep["scan"].append(file["scan"][i+split])
                ep["poses"].append(xy_yaw)
                rows.append((ep, index, side(ep["task"]), wp, float(braking[i])))
                audit["expert_rows"] += 1
                audit["waypoint_rows"] += int(wp is not None)
                audit["stop_positive"] += int(braking[i])
                audit["samples"].append({
                    "frame": int(i+split), "from_handoff_s": float(times[i]-times[0]),
                    "from_brake_s": float(times[i]-times[onset]), "stop": int(braking[i]),
                    "distance_m": float(np.linalg.norm(positions[i, :2]-config["goal"][:2])),
                    "actual_vx_m_s": float(xy_yaw[3]), "has_waypoints": wp is not None,
                })
    if not rows:
        raise ValueError(f"{root}: 无通过质量门槛的动态监督")
    return rows, audits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--dynamic", type=Path)
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument("--balance-dynamic", action="store_true")
    parser.add_argument("--hard-negatives", type=Path)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--waypoint-horizon", choices=("equal", "near"), default="equal",
                        help="near 将前四点设为 1.3，后六点设为 0.8，平均权重为 1")
    parser.add_argument("--optimizer-steps", type=int,
                        help="固定更新次数，每批 48 条，排列余量接入下一批")
    parser.add_argument("--stop-positive-weight", type=float,
                        help="显式设置正类 BCE 权重")
    args = parser.parse_args()
    if args.optimizer_steps is not None and args.optimizer_steps < 1:
        parser.error("--optimizer-steps 必须为正数")
    if args.stop_positive_weight is not None and (
            not np.isfinite(args.stop_positive_weight) or args.stop_positive_weight <= 0):
        parser.error("--stop-positive-weight 必须为有限正数")
    if args.balance_dynamic and args.dynamic is None:
        parser.error("--balance-dynamic 需要 --dynamic")
    if args.hard_negatives is not None and not args.balance_dynamic:
        parser.error("--hard-negatives 需要 --balance-dynamic")
    weights = args.weights_dir or args.root
    weights.mkdir(parents=True, exist_ok=True)
    _, original_native, matched, original = prepare(args.prior)
    old_tasks = json.loads((args.prior / "tasks.json").read_text())["tasks"]
    extra_tasks = json.loads((args.root / "tasks.json").read_text())["tasks"]
    tasks = {row["name"]: row for row in old_tasks + extra_tasks}
    extra = []
    attempts = []
    for task in extra_tasks:
        opposite = old_tasks[1 - side(task["name"])]
        for file in sorted(args.root.glob(f"episodes*/{task['name']}_*.h5")):
            ep = read_episode(file, task, opposite)
            attempts.append({"file": str(file), "task": task["name"], **ep["summary"]})
            if ep["summary"]["stable_stop_in_target_1s"]:
                extra.append(ep)
    if not all(any(ep["task"] == task["name"] for ep in extra) for task in extra_tasks):
        raise ValueError(f"补采缺少可信轨迹：{[ep['task'] for ep in extra]}")
    brake_audit = []
    for ep in original + extra:
        task = dict(tasks[ep["task"]], alternate=old_tasks[1 - side(ep["task"])])
        brake_audit.append(braking_labels(ep, task))
    holdout = lambda ep: ep["task"].startswith("pair03_")
    train_episodes = [ep for ep in original + extra if not holdout(ep)]
    test_episodes = [ep for ep in original if holdout(ep)]
    rows = [(ep, i, s, wp, float(ep["brake"][i])) for ep, i, s, wp in original_native if not holdout(ep)]
    for ep in extra:
        for i in range(len(ep["t"])):
            if i % 3 == 0 or (i < int(ep["motion_start"]) and i % 2 == 0):
                rows.append((ep, i, side(ep["task"]), ego_waypoints(ep["poses"][i], ep["future"][i]),
                             float(ep["brake"][i])))
    anchors = [(ep, i, wp) for ep, i, wp in matched if not holdout(ep)]
    for ep, i, wp in anchors:
        rows.extend((ep, i, s, wp[s], 0.0) for s in (0, 1))
    # Observed completion gives a paired binary label; only the expert-sourced row can have waypoints.
    for ep in train_episodes:
        s = side(ep["task"])
        for i in np.flatnonzero(ep["stop"])[::3]:
            rows.extend((ep, i, query, None, float(query == s)) for query in (0, 1))
        for i in range(0, int(ep["motion_start"]), 2):
            if not ep["task"].startswith("mid_"):
                continue
            rows.extend((ep, i, query, None, 0.0) for query in (0, 1))
    old_row_count = len(rows)
    dynamic_rows, dynamic_audit = dynamic_supervision(args.dynamic)
    rows.extend(dynamic_rows)
    reference_rows = len(rows)
    hard_rows, hard_audit = dynamic_supervision(args.hard_negatives, hard_negatives=True)
    rows.extend(hard_rows)

    backbone = Qwen3VLBackbone()
    cache = {}
    if args.feature_cache:
        args.feature_cache.mkdir(parents=True, exist_ok=True)

    def obs(ep, i):
        key = ep["file"], int(i)
        if key not in cache:
            if args.feature_cache:
                path = Path(ep["file"]).resolve()
                stat = path.stat()
                signature = repr((str(path), i, stat.st_size, stat.st_mtime_ns, PROMPTS,
                                  backbone.model_path)).encode()
                cached = args.feature_cache / (hashlib.sha256(signature).hexdigest()+".pt")
            else:
                cached = None
            if cached is not None and cached.exists():
                cache[key] = torch.load(cached, map_location="cpu", weights_only=True)
            else:
                cache[key] = observation(backbone, ep["rgb"][i], ep["scan"][i], ep["poses"][i][3])
                if cached is not None:
                    with cached.open("xb") as handle:
                        torch.save(cache[key], handle)
            if len(cache) % 60 == 0:
                print(f"编码 {len(cache)} 张", flush=True)
        return cache[key]

    x = [obs(ep, i) for ep, i, *_ in rows]
    cases = []
    for ep in train_episodes + test_episodes:
        split = "heldout_episode" if holdout(ep) else "train_episode"
        if args.dynamic is not None and holdout(ep):
            split = "heldout_episode_shared_start"
        s = side(ep["task"])
        for i in np.flatnonzero(ep["stop"])[-6::2]:
            cases.append((ep, i, s, 1, f"{split}:correct_terminal"))
            cases.append((ep, i, 1-s, 0, f"{split}:wrong_terminal_counterfactual"))
        if ep["task"].startswith(("mid_", "wrong_")):
            category = "mid_low_speed" if ep["task"].startswith("mid_") else "wrong_side_recovery"
            for i in range(int(ep["motion_start"])):
                if abs(ep["poses"][i, 3]) < 0.05:
                    cases.append((ep, i, s, 0, f"{split}:{category}"))
    for ep, i, *_ in cases:
        obs(ep, i)
    for ep, i, _ in matched:
        obs(ep, i)
    del backbone
    device = "cuda"
    y_wp = torch.tensor(np.stack([r[3] if r[3] is not None else np.zeros((10, 2), np.float32)
                                 for r in rows]), device=device).flatten(1)
    wp_mask = torch.tensor([r[3] is not None for r in rows], device=device)
    y_stop = torch.tensor([r[4] for r in rows], device=device)
    ids = torch.tensor([r[2] for r in rows], device=device)
    if not y_stop.any() or y_stop.all():
        raise ValueError("Stop 标签缺类")
    reference_prevalence = y_stop[:reference_rows].mean()
    weight = (1-reference_prevalence) / reference_prevalence
    if args.stop_positive_weight is not None:
        weight = torch.tensor(args.stop_positive_weight, device=device)
    pos_idx = torch.tensor([i for i in range(old_row_count, reference_rows) if rows[i][4] == 1])
    neg_idx = torch.tensor([i for i in range(old_row_count, reference_rows) if rows[i][4] == 0])
    hard_idx = torch.arange(reference_rows, len(rows))
    pos_draws = len(dynamic_rows)//2
    neg_draws = len(dynamic_rows)-pos_draws
    hard_draws = neg_draws//2 if hard_rows else 0
    if args.balance_dynamic and (not len(pos_idx) or not len(neg_idx)):
        raise ValueError("动态监督缺少正类或负类")

    def sample_epoch(generator):
        if not args.balance_dynamic:
            return torch.randperm(len(rows), generator=generator)
        positive = pos_idx[torch.randint(len(pos_idx), (pos_draws,), generator=generator)]
        negative = neg_idx[torch.randint(len(neg_idx), (neg_draws-hard_draws,), generator=generator)]
        subset = [torch.arange(old_row_count), positive, negative]
        if hard_draws:
            subset.append(hard_idx[torch.randint(len(hard_idx), (hard_draws,), generator=generator)])
        pool = torch.cat(subset)
        return pool[torch.randperm(len(pool), generator=generator)]

    def training_batches(generator):
        batch_size = 48
        if args.optimizer_steps is None:
            for _ in range(args.epochs):
                yield from sample_epoch(generator).split(batch_size)
            return
        draws = []
        remaining = args.optimizer_steps * batch_size
        while remaining:
            epoch = sample_epoch(generator)[:remaining]
            draws.append(epoch)
            remaining -= len(epoch)
        yield from torch.cat(draws).split(batch_size)

    horizon_weights = torch.ones(10, device=device)
    if args.waypoint_horizon == "near":
        horizon_weights[:4] = 1.3
        horizon_weights[4:] = 0.8
    results = {}
    for group in args.groups:
        arrays = tensors(x, ids, group)
        case_arrays = tensors([cache[ep["file"], i] for ep, i, *_ in cases],
                              torch.tensor([r[2] for r in cases], device=device), group)
        results[group] = []
        for seed in range(args.seed_count):
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = Head().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            initial_hash = hashlib.sha256()
            for name, parameter in model.state_dict().items():
                initial_hash.update(name.encode())
                initial_hash.update(parameter.cpu().numpy().tobytes())
            seen_batches = []
            for indices in training_batches(generator):
                seen_batches.append(indices)
                out = model(*(v[indices] for v in arrays))
                m = wp_mask[indices]
                rel = F.smooth_l1_loss(out[:, :20] / 0.25, y_wp[indices] / 0.25, reduction="none")
                if args.waypoint_horizon == "near":
                    rel = (rel.reshape(-1, 10, 2).mean(dim=-1) * horizon_weights).mean(dim=1)
                else:
                    rel = rel.mean(dim=1)
                wloss = (rel * m).sum() / m.sum().clamp(min=1)
                sloss = F.binary_cross_entropy_with_logits(out[:, 20], y_stop[indices], pos_weight=weight)
                opt.zero_grad(set_to_none=True)
                (wloss + 0.25 * sloss).backward()
                opt.step()
            sizes = {}
            for indices in seen_batches:
                sizes[len(indices)] = sizes.get(len(indices), 0) + 1
            counts = torch.bincount(torch.cat(seen_batches), minlength=len(rows))
            targets = y_stop.cpu().bool()
            sampling = {}
            for name, start, end in (("original", 0, old_row_count),
                                     ("dynamic", old_row_count, reference_rows),
                                     ("hard", reference_rows, len(rows))):
                values = counts[start:end]
                positive = int(values[targets[start:end]].sum())
                sampling[name] = {"positive": positive, "negative": int(values.sum()) - positive,
                                  "unique_rows": int((values > 0).sum())}
            training = {"optimizer_steps": len(seen_batches), "batch_sizes": sizes,
                        "initial_weights_sha256": initial_hash.hexdigest(),
                        "sampling": sampling, "learning_rate": 0.001, "schedule": "constant",
                        "waypoint_horizon_weights": horizon_weights.tolist(),
                        "stop_loss_weight": 0.25, "positive_bce_weight": float(weight),
                        "tail_handling": ("carry_to_next_batch" if args.optimizer_steps
                                          else "partial_batch_each_epoch")}
            model.eval()
            if seed == 0 or args.optimizer_steps is not None:
                with (weights / f"{group}_seed{seed}.pt").open("xb") as file:
                    torch.save({"state_dict": model.state_dict(), "group": group}, file)
            with torch.inference_mode():
                pred = model(*arrays)
                p = model(*case_arrays)[:, 20].sigmoid().tolist()
                audits = [{"source": ep["task"], "frame": int(i), "side": s, "target": label,
                           "set": section, "stop_probability": value}
                          for (ep, i, s, label, section), value in zip(cases, p)]
                directions = []
                for ep, i, wps in matched:
                    ob = cache[ep["file"], i]
                    pw = model(*tensors([ob, ob], torch.arange(2, device=device), group))[:, :20]
                    pw = pw.reshape(2, 10, 2).cpu().numpy()
                    tracks = [tracked_point(wp) for wp in pw]
                    labels = [tracked_point(wp) for wp in wps]
                    split = "heldout_episode" if holdout(ep) else "train_anchor"
                    if args.dynamic is not None and holdout(ep):
                        split = "heldout_episode_shared_start"
                    directions.append({"set": split,
                                       "episode": ep["task"], "frame": i,
                                       "label_late_y_m": wps[:, -5:, 1].mean(axis=1).tolist(),
                                       "late_y_m": pw[:, -5:, 1].mean(axis=1).tolist(),
                                       "track_xy": [xy.tolist() for xy, _ in tracks],
                                       "track_nominal_index": [j for _, j in tracks],
                                       "label_track_xy": [xy.tolist() for xy, _ in labels]})
                record = {"seed": seed, "train_wp_mae_m": float((pred[wp_mask, :20] - y_wp[wp_mask]).abs().mean()),
                          "directions": directions, "stop": audits, "training": training}
                results[group].append(record)
                print(group, seed, record["train_wp_mae_m"], flush=True)
    json_save(args.out, {"extra_attempts": attempts, "braking_labels": brake_audit, "prompts": PROMPTS,
                         "train_rows": len(rows), "old_train_rows": old_row_count,
                         "dynamic_train_rows": len(dynamic_rows), "dynamic_supervision": dynamic_audit,
                         "hard_train_rows": len(hard_rows), "hard_supervision": hard_audit,
                         "sampler": {"balanced_dynamic": args.balance_dynamic,
                                     "positive_bce_weight": float(weight),
                                     "epoch_draws": reference_rows,
                                     "old_epoch_draws": old_row_count,
                                     "dynamic_stop_epoch_draws": pos_draws if args.balance_dynamic else int(len(pos_idx)),
                                     "dynamic_continue_epoch_draws": (neg_draws-hard_draws if args.balance_dynamic else int(len(neg_idx))),
                                     "hard_continue_epoch_draws": hard_draws},
                         "train_waypoint_rows": int(wp_mask.sum()),
                         "train_stop_positive": int(y_stop.sum()), "epochs": args.epochs,
                         "train_episodes": [ep["file"] for ep in train_episodes],
                         "heldout_episodes": [ep["file"] for ep in test_episodes], "results": results})


if __name__ == "__main__":
    main()
