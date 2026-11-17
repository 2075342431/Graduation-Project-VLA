#!/usr/bin/env python3
"""生成 AutoVLA 兼容的 Ranger Mini 动作 codebook。

每个 token 表示 0.5 s 局部轨迹（6 个位姿，0.1 s 间隔），存成
[N, 6, 4, 2] 的车体四角轮廓，对应 AutoVLA 的 token_all['veh']。
token 0 固定为停车原语。

用法：
    /isaac-sim/python.sh vla/autovla/build_ranger_codebook.py --num-tokens 256
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]

WIDTH = 0.8          # Ranger Mini 车体宽（m，保守值）
LENGTH = 1.0         # Ranger Mini 车体长（m，保守值）
NUM_STEPS = 6        # 每个 token 的位姿数
TOKEN_DT = 0.1       # 位姿间隔（s），6 步共 0.5 s
V_MAX = 0.6          # 设计车速上限（m/s）
W_MAX = 0.8          # 设计角速度上限（rad/s）


def integrate(v0, v1, w0, w1):
    """恒定加速度/角加速度积分出 6 个位姿，返回 [6, 3] (x, y, yaw)。"""
    v = np.linspace(v0, v1, NUM_STEPS)
    w = np.linspace(w0, w1, NUM_STEPS)
    x = y = yaw = 0.0
    poses = []
    for i in range(NUM_STEPS):
        x += v[i] * np.cos(yaw) * TOKEN_DT
        y += v[i] * np.sin(yaw) * TOKEN_DT
        yaw += w[i] * TOKEN_DT
        poses.append((x, y, yaw))
    return np.asarray(poses, dtype=np.float32)


def contour(poses):
    """位姿 -> 四角轮廓 [6, 4, 2]，顺序与 AutoVLA cal_polygon_contour 一致。"""
    out = np.zeros((NUM_STEPS, 4, 2), dtype=np.float32)
    hl, hw = LENGTH / 2.0, WIDTH / 2.0
    for i, (x, y, h) in enumerate(poses):
        c, s = np.cos(h), np.sin(h)
        out[i, 0] = (x + hl * c - hw * s, y + hl * s + hw * c)  # left front
        out[i, 1] = (x + hl * c + hw * s, y + hl * s - hw * c)  # right front
        out[i, 2] = (x - hl * c + hw * s, y - hl * s - hw * c)  # right back
        out[i, 3] = (x - hl * c - hw * s, y - hl * s + hw * c)  # left back
    return out


def sample_params(seed):
    """网格 + 随机采样 (v0, v1, w0, w1)。"""
    rng = np.random.default_rng(seed)
    vs = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
    ws = np.linspace(-W_MAX, W_MAX, 9, dtype=np.float32)
    grid = np.array(np.meshgrid(vs, vs, ws, ws, indexing="ij")).reshape(4, -1).T
    rand = np.stack(
        [
            rng.uniform(0.0, V_MAX, 30000),
            rng.uniform(0.0, V_MAX, 30000),
            rng.uniform(-W_MAX, W_MAX, 30000),
            rng.uniform(-W_MAX, W_MAX, 30000),
        ],
        axis=1,
    ).astype(np.float32)
    return np.concatenate([grid, rand], axis=0)


def filter_params(params):
    """只保留前进、横向偏移和航向变化在合理范围内的原语。"""
    keep = []
    for p in params:
        if p[0] < 0.0 or p[1] < 0.0:
            continue
        poses = integrate(*p)
        if not np.isfinite(poses).all():
            continue
        if poses[-1, 0] < 0.01 and (p[0] + p[1]) > 0.05:
            continue
        if np.abs(poses[:, 1]).max() > 0.6 or np.abs(poses[:, 2]).max() > 0.7:
            continue
        keep.append(p)
    return np.asarray(keep, dtype=np.float32)


def kmeans(x, k, iters=40, seed=0, device="cpu"):
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    first = x[torch.randint(x.shape[0], (1,), generator=gen, device=device)].squeeze(0)
    centers = [first]
    d2 = ((x - first) ** 2).sum(1)
    for _ in range(1, k):
        idx = torch.multinomial(d2 / d2.sum(), 1, generator=gen)
        centers.append(x[idx].squeeze(0))
        d2 = torch.minimum(d2, ((x - centers[-1]) ** 2).sum(1))
    c = torch.stack(centers)
    for _ in range(iters):
        labels = torch.cat([torch.cdist(chunk, c).argmin(1) for chunk in x.split(8192)])
        counts = torch.zeros(k, device=device).index_add_(
            0, labels, torch.ones_like(labels, dtype=torch.float32)
        )
        sums = torch.zeros_like(c)
        sums.index_add_(0, labels, x)
        c = torch.where(counts[:, None] > 0, sums / counts.clamp(min=1)[:, None], c)
    return c.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-tokens", type=int, default=256)
    ap.add_argument("--out", type=Path, default=ROOT / "vla/autovla/ranger_codebook.pkl")
    ap.add_argument("--meta-out", type=Path, default=ROOT / "vla/autovla/ranger_codebook.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    params = filter_params(sample_params(args.seed))
    scale = np.array([V_MAX, V_MAX, W_MAX, W_MAX], dtype=np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    centers = kmeans(params / scale, args.num_tokens - 1, seed=args.seed, device=device) * scale

    stop = np.zeros(4, dtype=np.float32)
    all_params = np.concatenate([stop[None], centers], axis=0)
    tokens = np.stack([contour(integrate(*p)) for p in all_params]).astype(np.float32)

    assert tokens.shape == (args.num_tokens, NUM_STEPS, 4, 2), tokens.shape
    assert np.isfinite(tokens).all()
    assert np.allclose(tokens[0].mean(1), 0.0), "token 0 必须是停车原语（轮廓中心在原点）"

    meta = {
        "version": 1,
        "num_tokens": args.num_tokens,
        "num_steps": NUM_STEPS,
        "token_dt": TOKEN_DT,
        "token_horizon": NUM_STEPS * TOKEN_DT,
        "footprint": {"width": WIDTH, "length": LENGTH},
        "limits": {"v_max": V_MAX, "w_max": W_MAX},
        "params": all_params.tolist(),
        "samples_used": int(params.shape[0]),
        "seed": args.seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # 我们的代码读 npz（安全）；pkl 仅用于兼容 AutoVLA 的 ActionTokenizer。
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        veh=tokens,
        meta=np.array(json.dumps({k: v for k, v in meta.items() if k != "params"})),
    )
    with open(args.out, "wb") as f:
        pickle.dump({"token_all": {"veh": tokens}, "meta": meta}, f)
    with open(args.meta_out, "w") as f:
        json.dump({k: v for k, v in meta.items() if k != "params"}, f, indent=2)

    end = tokens[:, -1].mean(1)
    print(f"saved {args.out} shape={tokens.shape}")
    print(
        f"endpoint x [{end[:, 0].min():.3f}, {end[:, 0].max():.3f}] m, "
        f"y [{end[:, 1].min():.3f}, {end[:, 1].max():.3f}] m, "
        f"max |yaw| {np.abs(all_params[:, 2:].mean(1) * 0.5).max():.3f} rad"
    )
    print(f"stop token centered: {bool(np.allclose(tokens[0].mean(1), 0.0))}")


if __name__ == "__main__":
    main()
