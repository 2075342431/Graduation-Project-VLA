"""Train the Qwen3-VL feature -> lightweight waypoint head policy."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.data.episode_dataset import HORIZON, filter_success, list_episodes, split_paths  # noqa: E402
from vla.data.feature_dataset import FeatureEpisodeDataset  # noqa: E402
from vla.model_qwen import QwenVLAHead  # noqa: E402

WP_SCALE = torch.tensor([5.0, 2.0])
CMD_SCALE = torch.tensor([0.6, 0.8])


def make_loader(ds, batch_size, shuffle, workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)


def evaluate(model, loader, device):
    model.eval()
    ade_sum = fde_sum = stop_ok = n = 0
    with torch.no_grad():
        for b in loader:
            feature = b["feature"].to(device, non_blocking=True)
            goal = b["goal"].to(device)
            wp, stop_logit, _ = model(feature, goal, b["speed"].to(device))
            wp_gt = b["waypoints"].to(device)
            err = torch.norm(wp - wp_gt, dim=-1)
            ade_sum += err.mean(dim=1).sum().item()
            fde_sum += err[:, -1].sum().item()
            stop_ok += ((stop_logit > 0) == (b["stop"].to(device) > 0.5)).sum().item()
            n += feature.shape[0]
    return ade_sum / n, fde_sum / n, stop_ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/episodes")
    ap.add_argument("--episodes-root", default="", help="特征路径映射根，默认同 --data")
    ap.add_argument("--features", default="data/vlm_features/qwen3vl2b")
    ap.add_argument("--backbone-config", default="configs/vlm_qwen3vl_2b.json")
    ap.add_argument("--out", default="runs/vla_qwen")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 条 episode，便于冒烟")
    ap.add_argument("--include-failed", action="store_true")
    ap.add_argument("--use-goal", action="store_true",
                    help="oracle 上界消融：把目标坐标也作为输入")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    backbone = json.loads(Path(args.backbone_config).read_text())

    paths = list_episodes(args.data)
    if not args.include_failed:
        good = filter_success(paths)
        print(f"data: {len(good)}/{len(paths)} successful episodes", flush=True)
        paths = good
    if not paths:
        raise SystemExit(f"no episodes under {args.data}")
    if args.limit:
        paths = paths[:args.limit]
    train_paths, val_paths = split_paths(paths, args.val_frac, args.seed)
    if not val_paths:
        val_paths = train_paths
    episodes_root = args.episodes_root or args.data
    print(f"data: {len(paths)} episodes ({len(train_paths)} train / {len(val_paths)} val)",
          flush=True)

    train_ds = FeatureEpisodeDataset(train_paths, args.features,
                                     episodes_root=episodes_root,
                                     train=True, max_frames=args.max_frames,
                                     expected_backbone={
                                         "model": backbone["model"],
                                         "revision": backbone.get("revision"),
                                         "max_edge": backbone.get("max_edge", 448),
                                         "pooling": backbone.get("pooling", "last_token"),
                                         "feature_dim": backbone.get("feature_dim"),
                                     })
    val_ds = FeatureEpisodeDataset(val_paths, args.features,
                                   episodes_root=episodes_root,
                                   train=False, max_frames=args.max_frames,
                                   expected_backbone={
                                       "model": backbone["model"],
                                       "revision": backbone.get("revision"),
                                       "max_edge": backbone.get("max_edge", 448),
                                       "pooling": backbone.get("pooling", "last_token"),
                                       "feature_dim": backbone.get("feature_dim"),
                                   })
    print(f"frames: {len(train_ds)} train / {len(val_ds)} val, "
          f"feature_dim={train_ds.feature_dim}", flush=True)

    train_loader = make_loader(train_ds, args.batch, True, args.workers)
    val_loader = make_loader(val_ds, args.batch, False, args.workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QwenVLAHead(feature_dim=train_ds.feature_dim, num_waypoints=HORIZON,
                        use_goal=args.use_goal).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    writer = SummaryWriter(out / "tb")

    wp_scale = WP_SCALE.to(device)
    cmd_scale = CMD_SCALE.to(device)
    horizon_w = torch.linspace(1.0, 0.6, HORIZON, device=device)
    best_ade = float("inf")
    config = {
        "num_waypoints": HORIZON,
        "use_goal": bool(args.use_goal),
        "features_dir": args.features,
        "episodes_root": episodes_root,
        "backbone": {
            "model": backbone["model"],
            "revision": backbone.get("revision"),
            "max_edge": int(backbone.get("max_edge", 448)),
            "pooling": backbone.get("pooling", "last_token"),
            "attn": backbone.get("attn", "sdpa"),
            "feature_dim": int(train_ds.feature_dim),
        },
    }

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss = run_wp = run_stop = run_cmd = 0.0
        for step, b in enumerate(train_loader, 1):
            feature = b["feature"].to(device, non_blocking=True)
            goal = b["goal"].to(device)
            wp, stop_logit, cmd = model(feature, goal, b["speed"].to(device))
            wp_gt = b["waypoints"].to(device)
            loss_wp = F.smooth_l1_loss(wp / wp_scale, wp_gt / wp_scale,
                                       beta=0.05, reduction="none")
            loss_wp = (loss_wp.mean(-1) * horizon_w).mean()
            loss_stop = F.binary_cross_entropy_with_logits(
                stop_logit, b["stop"].to(device),
                pos_weight=torch.tensor([3.0], device=device))
            loss_cmd = F.smooth_l1_loss(cmd / cmd_scale, b["cmd"].to(device) / cmd_scale,
                                        beta=0.05)
            loss = loss_wp + 0.5 * loss_stop + 0.2 * loss_cmd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            run_loss += loss.item()
            run_wp += loss_wp.item()
            run_stop += loss_stop.item()
            run_cmd += loss_cmd.item()
            if step % 20 == 0:
                print(f"  ep{epoch} step {step}/{len(train_loader)} "
                      f"loss {run_loss / step:.4f} wp {run_wp / step:.4f} "
                      f"stop {run_stop / step:.4f} cmd {run_cmd / step:.4f}", flush=True)

        sched.step()
        ade, fde, stop_acc = evaluate(model, val_loader, device)
        n = max(len(train_loader), 1)
        writer.add_scalar("train/loss", run_loss / n, epoch)
        writer.add_scalar("train/wp", run_wp / n, epoch)
        writer.add_scalar("train/stop", run_stop / n, epoch)
        writer.add_scalar("train/cmd", run_cmd / n, epoch)
        writer.add_scalar("val/ade", ade, epoch)
        writer.add_scalar("val/fde", fde, epoch)
        writer.add_scalar("val/stop_acc", stop_acc, epoch)
        print(f"epoch {epoch}/{args.epochs} {time.time() - t0:.1f}s "
              f"val ADE {ade:.3f} m FDE {fde:.3f} m stop {stop_acc:.3f}", flush=True)

        ckpt = {
            "state_dict": model.state_dict(),
            "config": config,
            "val": {"ade": ade, "fde": fde, "stop_acc": stop_acc},
            "epoch": epoch,
        }
        torch.save(ckpt, out / "last.pt")
        if ade < best_ade:
            best_ade = ade
            torch.save(ckpt, out / "best.pt")
            print(f"  saved best ADE {ade:.3f}", flush=True)

    writer.close()
    (out / "summary.json").write_text(json.dumps({
        "episodes": paths, "train": train_paths, "val": val_paths,
        "best_ade": best_ade, "config": config,
    }, indent=2))
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
