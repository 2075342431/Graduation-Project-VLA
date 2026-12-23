"""Frozen-feature probe: can CTE / heading be decoded from cached features?

    /isaac-sim/python.sh scripts/probe_features.py \
        --features data/vlm_features/qwen3vl2b_spatial --data data/episodes/field

Splits complete episodes into train/val, fits a small probe, reports MAE and
Pearson correlation on held-out episodes. Run once per feature cache to compare
last-token vs spatial tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.data.episode_dataset import filter_success, list_episodes, split_paths  # noqa: E402
from vla.data.feature_dataset import FeatureEpisodeDataset  # noqa: E402


class Probe(nn.Module):
    def __init__(self, num_tokens, dim, hidden=128):
        super().__init__()
        self.num_tokens = num_tokens
        if num_tokens > 1:
            grid = int(round((num_tokens - 1) ** 0.5))
            self.spatial = grid * grid == num_tokens - 1
            if self.spatial:
                self.conv = nn.Sequential(
                    nn.Conv2d(dim, 32, 1), nn.ReLU(inplace=True))
                feat = 32 * grid * grid
            else:
                self.conv = None
                feat = (num_tokens - 1) * dim
            self.fc = nn.Sequential(
                nn.Linear(feat, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))
        else:
            self.conv = None
            self.fc = nn.Sequential(
                nn.Linear(dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))

    def forward(self, feature):
        if feature.dim() == 2:
            return self.fc(feature)
        if self.spatial:
            b, n, d = feature.shape
            grid = int(round((n - 1) ** 0.5))
            x = feature[:, :grid * grid].reshape(b, grid, grid, d).permute(0, 3, 1, 2)
            x = self.conv(x).flatten(1)
        else:
            x = feature[:, :-1].flatten(1)
        return self.fc(x)


def run(args):
    paths = filter_success(list_episodes(args.data))
    if args.match:
        paths = [p for p in paths if args.match in p]
    train_paths, val_paths = split_paths(paths, args.val_frac, args.seed)
    if not val_paths:
        val_paths = train_paths
    root = Path(args.features)
    train_ds = FeatureEpisodeDataset(train_paths, root, episodes_root=args.data,
                                     train=False, max_frames=args.max_frames)
    val_ds = FeatureEpisodeDataset(val_paths, root, episodes_root=args.data,
                                   train=False, max_frames=args.max_frames)
    print(f"probe: {len(train_ds)} train / {len(val_ds)} val frames, "
          f"tokens={train_ds.num_tokens} dim={train_ds.feature_dim}", flush=True)

    tl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    vl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Probe(train_ds.num_tokens, train_ds.feature_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = n = 0
        for b in tl:
            f = b["feature"].to(device)
            target = torch.stack([b["cte"], b["heading"]], -1).to(device)
            mask = torch.isfinite(target).all(-1)
            if not mask.any():
                continue
            pred = model(f)[mask]
            tgt = target[mask]
            loss = F.smooth_l1_loss(pred / 0.25, tgt / 0.25, beta=0.05, reduction="none")
            if args.weighted:
                w = 1.0 + 3.0 * torch.clamp(tgt.abs() / 0.2, 0.0, 1.0).max(-1).values
                loss = (loss.mean(-1) * w).sum() / w.sum()
            else:
                loss = loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * int(mask.sum())
            n += int(mask.sum())
        print(f"probe: epoch {epoch}/{args.epochs} loss {total / max(n, 1):.4f}",
              flush=True)

    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for b in vl:
            f = b["feature"].to(device)
            target = torch.stack([b["cte"], b["heading"]], -1).to(device)
            mask = torch.isfinite(target).all(-1)
            if mask.any():
                preds.append(model(f)[mask].cpu())
                gts.append(target[mask].cpu())
    if not preds:
        print("probe: no finite val labels", flush=True)
        return
    p = torch.cat(preds).numpy()
    g = torch.cat(gts).numpy()
    out = {}
    for i, name in enumerate(("cte", "heading")):
        mae = float(np.mean(np.abs(p[:, i] - g[:, i])))
        corr = float(np.corrcoef(p[:, i], g[:, i])[0, 1]) if p[:, i].std() > 1e-9 else 0.0
        out[name] = {"mae": mae, "corr": corr}
        print(f"probe: {name:8s} mae={mae:.4f} corr={corr:+.3f}", flush=True)
        hi = np.abs(g[:, i]) > args.info_thresh
        if hi.sum() > 2:
            mae_hi = float(np.mean(np.abs(p[hi, i] - g[hi, i])))
            corr_hi = (float(np.corrcoef(p[hi, i], g[hi, i])[0, 1])
                       if p[hi, i].std() > 1e-9 else 0.0)
            print(f"probe: {name:8s} |gt|>{args.info_thresh}: n={int(hi.sum())} "
                  f"mae={mae_hi:.4f} corr={corr_hi:+.3f}", flush=True)
            out[name]["informative"] = {"n": int(hi.sum()), "mae": mae_hi,
                                        "corr": corr_hi}
    if args.per_episode:
        print("probe: per-episode (pred_mean vs gt_mean, corr)", flush=True)
        for path in val_paths:
            ds = FeatureEpisodeDataset([path], root, episodes_root=args.data,
                                       train=False, max_frames=args.max_frames)
            ep_p = []
            with torch.no_grad():
                for i in range(0, len(ds), 256):
                    idx = list(range(i, min(i + 256, len(ds))))
                    f = torch.stack([ds[j]["feature"] for j in idx]).to(device)
                    ep_p.append(model(f).cpu())
            ep_p = torch.cat(ep_p).numpy()
            ep_g = np.array([[ds[j]["cte"].item(), ds[j]["heading"].item()]
                             for j in range(len(ds))])
            for i, name in enumerate(("cte", "heading")):
                m = np.isfinite(ep_g[:, i])
                corr = (float(np.corrcoef(ep_p[m, i], ep_g[m, i])[0, 1])
                        if m.sum() > 2 and ep_p[m, i].std() > 1e-9 else 0.0)
                print(f"  {Path(path).parent.name:14s} {name:8s} "
                      f"pred_mean={ep_p[m, i].mean():+.3f} gt_mean={ep_g[m, i].mean():+.3f} "
                      f"corr={corr:+.2f}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"probe: wrote {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/vlm_features/qwen3vl2b_spatial")
    ap.add_argument("--data", default="data/episodes/field")
    ap.add_argument("--out", default="data/probe_spatial.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--match", default="", help="只保留路径含该子串的 episode")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--weighted", action="store_true",
                    help="按 |CTE|/|heading| 放大回正帧的损失")
    ap.add_argument("--per-episode", action="store_true",
                    help="打印每条验证 episode 的预测均值与相关")
    ap.add_argument("--info-thresh", type=float, default=0.05,
                    help="只在该阈值以上的真值帧上单独统计")
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
