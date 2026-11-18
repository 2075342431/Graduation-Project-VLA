"""离线诊断：换语言指令 / 换目标点时，策略输出的路点是否真的变化。

用法：
    /isaac-sim/python.sh scripts/probe_instruction.py --ckpt runs/vla_bc/best.pt \
        --data data/episodes/orchard --frames 12

指标：
    instr_diff  固定目标点、遍历指令，两两路点 L2 距离（m）
    goal_diff   固定指令、改变目标点，两两路点 L2 距离（m）
    stop_spread 不同指令下 stop logit 的极差（sigmoid 前）
语言导航要求 instr_diff 显著大于 0；若接近 0，说明模型只学了直行。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, ".")

from vla.data.episode_dataset import EpisodeDataset  # noqa: E402
from vla.model import VLAWaypointNet  # noqa: E402


def pairwise_mean(out):
    """out: [N, C, K, 2] -> mean/max pairwise L2 over C."""
    n, c = out.shape[:2]
    iu = np.triu_indices(c, 1)
    d = np.linalg.norm(out[:, :, None] - out[:, None], axis=(-1, -2))
    vals = d[:, iu[0], iu[1]]
    return float(vals.mean()), float(vals.max())


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    use_goal = bool(config.get("use_goal", True))
    embeds = ckpt["text_embeds"].float()
    model = VLAWaypointNet(embeds, num_waypoints=config["num_waypoints"],
                           pretrained=False, use_goal=use_goal)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, config, list(config["instructions"]), use_goal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/vla_bc/best.pt")
    ap.add_argument("--data", default="data/episodes/orchard")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, config, instructions, use_goal = load_model(args.ckpt)
    print(f"checkpoint use_goal={use_goal}, instructions={len(instructions)}", flush=True)

    paths = sorted(glob.glob(args.data + "/**/*.h5", recursive=True))[:args.episodes]
    ds = EpisodeDataset(paths, {s: i for i, s in enumerate(instructions)}, train=False)
    idxs = np.linspace(0, len(ds) - 1, min(args.frames, len(ds))).astype(int)

    # 固定目标（车体系 2 m 正前方，归一化）；以及一组变化的目标
    fixed_goal = torch.tensor([[2.0 / 5.0, 0.0, 2.0 / 5.0]])
    raw_goals = [(2.0, 0.0), (4.0, 0.0), (2.0, -1.0), (2.0, 1.0), (1.0, 0.0)]
    goals = torch.tensor([[dx / 5.0, dy / 5.0, math.hypot(dx, dy) / 5.0]
                          for dx, dy in raw_goals], dtype=torch.float32)

    instr_out, goal_out, stop_spread = [], [], []
    speed = torch.zeros(1, 1)
    with torch.inference_mode():
        for idx in idxs:
            img = ds[int(idx)]["image"][None]
            outs, stop_logits = [], []
            for ti in range(len(instructions)):
                wp, st, _ = model(img, torch.tensor([ti]), fixed_goal, speed)
                outs.append(wp[0].numpy())
                stop_logits.append(float(st))
            instr_out.append(np.stack(outs))
            stop_spread.append(max(stop_logits) - min(stop_logits))

            if use_goal:
                gouts = []
                for gi in range(len(goals)):
                    wp, _, _ = model(img, torch.tensor([0]), goals[gi:gi + 1], speed)
                    gouts.append(wp[0].numpy())
                goal_out.append(np.stack(gouts))

    instr_out = np.stack(instr_out)
    i_mean, i_max = pairwise_mean(instr_out)
    g_mean = g_max = None
    if goal_out:
        g_mean, g_max = pairwise_mean(np.stack(goal_out))

    result = {
        "checkpoint": args.ckpt,
        "use_goal": use_goal,
        "frames": int(len(idxs)),
        "instructions": len(instructions),
        "instr_waypoint_diff_mean_m": round(i_mean, 4),
        "instr_waypoint_diff_max_m": round(i_max, 4),
        "goal_waypoint_diff_mean_m": None if g_mean is None else round(g_mean, 4),
        "goal_waypoint_diff_max_m": None if g_max is None else round(g_max, 4),
        "stop_logit_spread_mean": round(float(np.mean(stop_spread)), 4),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
