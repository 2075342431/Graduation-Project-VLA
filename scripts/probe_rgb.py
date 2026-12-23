"""Raw-pixel probe: can CTE / heading be decoded from downsampled RGB alone?

    /isaac-sim/python.sh scripts/probe_rgb.py \
        --data data/episodes/field_v2/field_s000_offset --weighted --per-episode

Lower bound of the probing ladder: 128x224 RGB -> small CNN. Compare with
probe_features.py (frozen Qwen3-VL tokens) on the same split. Held-out episodes
only; per-episode pred_mean should follow gt_mean sign for offset conditions.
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.data.episode_dataset import (EpisodeDataset, filter_success,  # noqa: E402
                                      list_episodes, split_paths)


class RGBOnly(Dataset):
    def __init__(self, paths, max_frames=0):
        self.ds = EpisodeDataset(paths, {"": 0}, train=False, augment=False,
                                 max_frames=max_frames)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        b = self.ds[i]
        return {"image": b["image"], "cte": b["cte"], "heading": b["heading"]}


class Probe(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4))
        self.fc = nn.Sequential(
            nn.Linear(64 * 16, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))

    def forward(self, image):
        return self.fc(self.body(image).flatten(1))


def mean_metrics(p, g, name):
    mae = float(np.mean(np.abs(p - g)))
    corr = float(np.corrcoef(p, g)[0, 1]) if p.std() > 1e-9 else 0.0
    print(f"probe: {name:8s} mae={mae:.4f} corr={corr:+.3f}", flush=True)
    return {"mae": mae, "corr": corr}


def predict(model, ds, device, batch=128):
    out = []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            idx = list(range(i, min(i + batch, len(ds))))
            f = torch.stack([ds[j]["image"] for j in idx]).to(device)
            out.append(model(f).cpu())
    return torch.cat(out).numpy()


def run(args):
    paths = filter_success(list_episodes(args.data))
    if args.match:
        paths = [p for p in paths if args.match in p]
    train_paths, val_paths = split_paths(paths, args.val_frac, args.seed)
    if not val_paths:
        val_paths = train_paths
    train_ds = RGBOnly(train_paths, args.max_frames)
    val_ds = RGBOnly(val_paths, args.max_frames)
    print(f"probe: {len(train_ds)} train / {len(val_ds)} val frames, "
          f"{len(train_paths)}/{len(val_paths)} episodes", flush=True)

    tl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, persistent_workers=args.workers > 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Probe().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = n = 0
        for b in tl:
            f = b["image"].to(device)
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
    p = predict(model, val_ds, device, args.batch)
    g = np.array([[val_ds[j]["cte"].item(), val_ds[j]["heading"].item()]
                  for j in range(len(val_ds))])
    out = {}
    for i, name in enumerate(("cte", "heading")):
        m = np.isfinite(g[:, i])
        out[name] = mean_metrics(p[m, i], g[m, i], name)
        hi = m & (np.abs(g[:, i]) > args.info_thresh)
        if hi.sum() > 2:
            print(f"probe: {name:8s} |gt|>{args.info_thresh}: n={int(hi.sum())}",
                  flush=True)
            out[name]["informative"] = mean_metrics(p[hi, i], g[hi, i], name)
    if args.per_episode:
        print("probe: per-episode (pred_mean vs gt_mean, corr)", flush=True)
        for path in val_paths:
            ds = RGBOnly([path], args.max_frames)
            ep_p = predict(model, ds, device, args.batch)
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
    ap.add_argument("--data", default="data/episodes/field_v2/field_s000_offset")
    ap.add_argument("--out", default="data/probe_rgb_v2.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4,
                    help="JPEG 解码在 CPU，单 worker 时 GPU 会空等")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--match", default="")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--per-episode", action="store_true")
    ap.add_argument("--info-thresh", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
