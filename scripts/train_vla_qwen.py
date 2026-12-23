"""Train the Qwen3-VL feature -> lightweight waypoint head policy."""

from __future__ import annotations

import argparse
import hashlib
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
from vla.data.artifacts import ARTIFACT_VERSION, encoder_metadata, file_sha256, manifest_sha256, state_sha256
from vla.data.experiment_manifest import load_experiment_split, load_orchard_split  # noqa: E402
from vla.data.feature_dataset import FeatureEpisodeDataset  # noqa: E402
from vla.model_qwen import (  # noqa: E402
    QwenFusionHead, QwenGeomFusionHead, QwenSpatialHead, QwenVLAHead)

WP_SCALE = torch.tensor([5.0, 2.0])
WP_SCALE_Y_DEFAULT = 2.0
CMD_SCALE = torch.tensor([0.6, 0.8])


def make_loader(ds, batch_size, shuffle, workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)


def model_inputs(model, b, device):
    kw = {}
    if "lidar" in b:
        kw["lidar"] = b["lidar"].to(device, non_blocking=True)
    return kw


def masked_mean(loss, mask):
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def evaluate(model, loader, device):
    model.eval()
    ade_sum = fde_sum = stop_ok = n_wp = n_stop = 0
    cte_sum = cte_n = head_sum = head_n = 0
    cte_preds, cte_gts = [], []
    with torch.no_grad():
        for b in loader:
            feature = b["feature"].to(device, non_blocking=True)
            goal = b["goal"].to(device)
            aux = model(feature, goal, b["speed"].to(device),
                        return_aux=True, **model_inputs(model, b, device))
            wp, stop_logit, _, cte_pred = aux[:4]
            head_pred = aux[4] if len(aux) > 4 else None
            wp_gt = b["waypoints"].to(device)
            err = torch.norm(wp - wp_gt, dim=-1)
            wp_mask = b["waypoint_mask"].to(device)
            count = wp_mask.sum(1)
            valid = count > 0
            ade_sum += ((err * wp_mask).sum(1)[valid] / count[valid]).sum().item()
            last = (wp_mask * torch.arange(1, err.shape[1] + 1, device=device)).amax(1)
            fde_sum += err[valid, last[valid] - 1].sum().item()
            n_wp += int(valid.sum().item())
            stop_mask = b["stop_mask"].to(device)
            stop_ok += (((stop_logit > 0) == (b["stop"].to(device) > 0.5)) & stop_mask).sum().item()
            n_stop += int(stop_mask.sum().item())
            cte_gt = b["cte"].to(device)
            mask = torch.isfinite(cte_gt)
            cte_sum += (cte_pred[mask] - cte_gt[mask]).abs().sum().item()
            cte_n += int(mask.sum().item())
            cte_preds.append(cte_pred[mask].cpu())
            cte_gts.append(cte_gt[mask].cpu())
            if head_pred is not None:
                hgt = b["heading"].to(device)
                hmask = torch.isfinite(hgt)
                head_sum += (head_pred[hmask] - hgt[hmask]).abs().sum().item()
                head_n += int(hmask.sum().item())
    cte_mae = cte_sum / cte_n if cte_n else float("nan")
    corr = float("nan")
    if cte_preds:
        p = torch.cat(cte_preds)
        g = torch.cat(cte_gts)
        if p.numel() > 2 and p.std() > 1e-6 and g.std() > 1e-6:
            corr = float(torch.corrcoef(torch.stack([p, g]))[0, 1])
    head_mae = head_sum / head_n if head_n else float("nan")
    if not n_wp:
        raise ValueError("验证集没有有效路点监督")
    return ade_sum / n_wp, fde_sum / n_wp, stop_ok / n_stop if n_stop else float("nan"), cte_mae, corr, head_mae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/episodes",
                    help="episode 根目录，可用逗号分隔多个（如 field_v2 + coverage_v1）")
    ap.add_argument("--episodes-root", default="", help="特征路径映射根，默认同 --data")
    ap.add_argument("--experiment-manifest", help="按显式场景和 episode 清单训练与验证")
    ap.add_argument("--orchard-manifest", help="精修果园 V2 导出的固定快照清单")
    ap.add_argument("--legacy-artifacts", action="store_true", help="显式兼容历史缺项")
    ap.add_argument("--features", default="data/vlm_features/qwen3vl2b",
                    help="特征根目录；多个 --data 时用逗号一一对应，或给一个公共根")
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
    ap.add_argument("--arch", default="mlp",
                    choices=("mlp", "spatial", "fusion", "geomfusion"),
                    help="mlp=last-token 基线；spatial=空间 token；"
                         "fusion=空间 token + 雷达分箱；"
                         "geomfusion=雷达塔显式回归 CTE/heading 再融进 waypoint 头")
    ap.add_argument("--cte-weight", type=float, default=0.3,
                    help="横向偏差辅助头损失权重，0=关闭")
    ap.add_argument("--heading-weight", type=float, default=0.3,
                    help="航向误差辅助头损失权重，0=关闭")
    ap.add_argument("--smooth-weight", type=float, default=0.1,
                    help="waypoint 二阶差分平滑损失权重，0=关闭")
    ap.add_argument("--recovery-weight", type=float, default=3.0,
                    help="按 |CTE|/|heading| 放大回正帧 waypoint 损失的倍数，0=关闭")
    ap.add_argument("--geom-wp-weight", type=float, default=0.0,
                    help="geomfusion：几何残差支路单独对齐 waypoint 横向目标的权重")
    ap.add_argument("--wp-scale-y", type=float, default=WP_SCALE_Y_DEFAULT,
                    help="waypoint 横向归一化尺度 m；越小横向损失权重越大")
    ap.add_argument("--ideal-waypoints", action="store_true",
                    help="按中心线重算前视 waypoint（示范自身回正太慢时使用）")
    ap.add_argument("--waypoint-horizon", choices=("legacy", "equal", "near"), default="legacy",
                    help="路点时域权重，equal 与 near 的平均权重均为 1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.orchard_manifest and (args.experiment_manifest or args.limit):
        ap.error("果园快照需要使用完整的固定划分")
    if args.experiment_manifest and (args.use_goal or args.ideal_waypoints or args.limit
                                     or args.arch in ("fusion", "geomfusion")):
        ap.error("清单训练使用 RGB、语言和车速输入，路点来自专家实际轨迹")

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        ap.error(f"输出目录必须为空，避免覆盖已有实验：{out}")
    backbone = json.loads(Path(args.backbone_config).read_text())

    data_roots = [d.strip() for d in args.data.split(",") if d.strip()]
    paths = []
    for d in data_roots:
        paths.extend(list_episodes(d))
    if args.orchard_manifest:
        train_paths, val_paths = load_orchard_split(args.orchard_manifest, paths)
        paths = train_paths + val_paths
    elif args.experiment_manifest:
        try:
            train_paths, val_paths = load_experiment_split(args.experiment_manifest, paths)
            if not args.include_failed:
                train_paths, val_paths = filter_success(train_paths), filter_success(val_paths)
            if not train_paths or not val_paths:
                raise ValueError("清单训练与验证都需要至少一条可用 episode")
        except (OSError, ValueError, KeyError) as exc:
            ap.error(str(exc))
        paths = train_paths + val_paths
    elif not args.include_failed:
        good = filter_success(paths)
        print(f"data: {len(good)}/{len(paths)} successful episodes", flush=True)
        paths = good
    if not paths:
        raise SystemExit(f"no episodes under {args.data}")
    if args.limit:
        paths = paths[:args.limit]
    if not (args.experiment_manifest or args.orchard_manifest):
        train_paths, val_paths = split_paths(paths, args.val_frac, args.seed)
        if not val_paths:
            val_paths = train_paths
    episodes_root = args.episodes_root or args.data
    print(f"data: {len(paths)} episodes ({len(train_paths)} train / {len(val_paths)} val)",
          flush=True)

    use_lidar = args.arch in ("fusion", "geomfusion")
    pooling = "last_token" if args.arch == "mlp" else "spatial"
    encoder = encoder_metadata(model=backbone["model"], revision=backbone.get("revision"),
                               max_edge=backbone.get("max_edge", 448), pooling=pooling,
                               pool_grid=backbone.get("pool_grid", 8), attn=backbone.get("attn", "sdpa"),
                               feature_dim=backbone["feature_dim"])
    train_ds = FeatureEpisodeDataset(train_paths, args.features,
                                     episodes_root=episodes_root,
                                     train=True, max_frames=args.max_frames,
                                     use_lidar=use_lidar,
                                     ideal_waypoints=args.ideal_waypoints, encoder=encoder,
                                     legacy_artifacts=args.legacy_artifacts)
    val_ds = FeatureEpisodeDataset(val_paths, args.features,
                                   episodes_root=episodes_root,
                                   train=False, max_frames=args.max_frames,
                                   use_lidar=use_lidar,
                                   ideal_waypoints=args.ideal_waypoints, encoder=encoder,
                                     legacy_artifacts=args.legacy_artifacts)
    if (train_ds.feature_dim, train_ds.num_tokens) != (val_ds.feature_dim, val_ds.num_tokens):
        raise ValueError("训练和验证缓存形状冲突")
    if not args.orchard_manifest and any(
        item["task_protocol"] == "refined_orchard_v2" for item in train_ds.artifacts + val_ds.artifacts
    ):
        ap.error("精修果园 V2 必须提供 --orchard-manifest，避免随机切分破坏研究划分")
    print(f"frames: {len(train_ds)} train / {len(val_ds)} val, "
          f"feature_dim={train_ds.feature_dim}", flush=True)

    train_loader = make_loader(train_ds, args.batch, True, args.workers)
    val_loader = make_loader(val_ds, args.batch, False, args.workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.arch in ("spatial", "fusion", "geomfusion"):
        head_cls = {"fusion": QwenFusionHead,
                    "geomfusion": QwenGeomFusionHead}.get(args.arch, QwenSpatialHead)
        extra = {"lidar_dim": train_ds.lidar_dim} if use_lidar else {}
        model = head_cls(feature_dim=train_ds.feature_dim,
                         num_waypoints=HORIZON,
                         num_tokens=train_ds.num_tokens,
                         pool_grid=int(round((train_ds.num_tokens - 1) ** 0.5)),
                         use_goal=args.use_goal, **extra).to(device)
    else:
        model = QwenVLAHead(feature_dim=train_ds.feature_dim, num_waypoints=HORIZON,
                            use_goal=args.use_goal).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    writer = SummaryWriter(out / "tb")

    wp_scale = torch.tensor([WP_SCALE[0].item(), args.wp_scale_y], device=device)
    cmd_scale = CMD_SCALE.to(device)
    horizon_w = torch.linspace(1.0, 0.6, HORIZON, device=device)
    if args.waypoint_horizon == "equal":
        horizon_w.fill_(1.0)
    elif args.waypoint_horizon == "near":
        horizon_w[:4] = 1.3
        horizon_w[4:] = 0.8
    initial_hash = hashlib.sha256()
    for name, parameter in model.state_dict().items():
        initial_hash.update(name.encode())
        initial_hash.update(parameter.cpu().numpy().tobytes())
    batch_sizes = {}
    best_ade = float("inf")
    config = {
        "arch": args.arch,
        "num_waypoints": HORIZON,
        "num_tokens": int(train_ds.num_tokens),
        "use_goal": bool(args.use_goal),
        "use_lidar": bool(use_lidar),
        "lidar_dim": int(train_ds.lidar_dim),
        "cte_weight": float(args.cte_weight),
        "heading_weight": float(args.heading_weight),
        "smooth_weight": float(args.smooth_weight),
        "recovery_weight": float(args.recovery_weight),
        "wp_scale_y": float(args.wp_scale_y),
        "geom_wp_weight": float(args.geom_wp_weight),
        "ideal_waypoints": bool(args.ideal_waypoints),
        "features_dir": args.features,
        "episodes_root": episodes_root,
        "backbone": encoder,
    }

    config["waypoint_horizon_weights"] = horizon_w.tolist()
    config["label_protocols"] = sorted({item["task_protocol"] for item in train_ds.artifacts + val_ds.artifacts})
    manifest = {key: config[key] for key in
                ("backbone", "arch", "num_tokens", "num_waypoints", "use_goal", "lidar_dim", "label_protocols")}
    split_manifest = args.orchard_manifest or args.experiment_manifest
    manifest.update(artifact_version=ARTIFACT_VERSION, train=train_ds.artifacts, val=val_ds.artifacts,
                    split_manifest_sha256=file_sha256(split_manifest) if split_manifest else None,
                    legacy_artifacts=any(not item["cache_verified"]
                                         for item in train_ds.artifacts + val_ds.artifacts))
    manifest_digest = manifest_sha256(manifest)
    (out / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    learning_rates = []
    for epoch in range(1, args.epochs + 1):
        learning_rates.append(opt.param_groups[0]["lr"])
        model.train()
        t0 = time.time()
        run_loss = run_wp = run_stop = run_cmd = run_cte = run_head = run_smooth = 0.0
        run_geom = 0.0
        for step, b in enumerate(train_loader, 1):
            feature = b["feature"].to(device, non_blocking=True)
            goal = b["goal"].to(device)
            aux = model(feature, goal, b["speed"].to(device),
                        return_aux=True, **model_inputs(model, b, device))
            wp, stop_logit, cmd, cte_pred = aux[:4]
            head_pred = aux[4] if len(aux) > 4 else None
            wp_gt = b["waypoints"].to(device)
            loss_wp = F.smooth_l1_loss(wp / wp_scale, wp_gt / wp_scale,
                                       beta=0.05, reduction="none")
            cte_gt = b["cte"].to(device)
            head_gt = b["heading"].to(device)
            with torch.no_grad():
                rec = torch.nan_to_num(cte_gt.abs() / 0.2, nan=0.0).clamp(0.0, 1.0)
                rec = torch.maximum(
                    rec,
                    torch.nan_to_num(head_gt.abs() / 0.12, nan=0.0).clamp(0.0, 1.0))
                sample_w = 1.0 + args.recovery_weight * rec
            wp_mask = b["waypoint_mask"].to(device)
            stop_mask = b["stop_mask"].to(device)
            loss_wp = masked_mean(loss_wp.mean(-1) * horizon_w, wp_mask * sample_w[:, None])
            loss_stop = masked_mean(F.binary_cross_entropy_with_logits(
                stop_logit, b["stop"].to(device), reduction="none",
                pos_weight=torch.tensor([3.0], device=device)), stop_mask)
            loss_cmd = masked_mean(F.smooth_l1_loss(
                cmd / cmd_scale, b["cmd"].to(device) / cmd_scale,
                beta=0.05, reduction="none").mean(-1), stop_mask)
            cte_mask = torch.isfinite(cte_gt)
            if cte_mask.any() and args.cte_weight > 0:
                loss_cte = F.smooth_l1_loss(
                    cte_pred[cte_mask] / 0.25, cte_gt[cte_mask] / 0.25, beta=0.05)
            else:
                loss_cte = torch.zeros((), device=device)
            head_mask = torch.isfinite(head_gt)
            if head_pred is not None and head_mask.any() and args.heading_weight > 0:
                loss_head = F.smooth_l1_loss(
                    head_pred[head_mask] / 0.25, head_gt[head_mask] / 0.25, beta=0.05)
            else:
                loss_head = torch.zeros((), device=device)
            if args.smooth_weight > 0:
                d2 = wp[:, 2:] - 2 * wp[:, 1:-1] + wp[:, :-2]
                loss_smooth = masked_mean(F.smooth_l1_loss(
                    d2 / wp_scale, torch.zeros_like(d2), beta=0.05, reduction="none").mean(-1),
                    wp_mask[:, 2:] & wp_mask[:, 1:-1] & wp_mask[:, :-2])
            else:
                loss_smooth = torch.zeros((), device=device)
            if len(aux) > 5 and args.geom_wp_weight > 0:
                wg = aux[5]
                loss_geom = masked_mean(F.smooth_l1_loss(
                    wg[:, :, 1] / wp_scale[1], wp_gt[:, :, 1] / wp_scale[1],
                    beta=0.05, reduction="none"), wp_mask)
            else:
                loss_geom = torch.zeros((), device=device)
            loss = (loss_wp + 0.5 * loss_stop + 0.2 * loss_cmd
                    + args.cte_weight * loss_cte
                    + args.heading_weight * loss_head
                    + args.smooth_weight * loss_smooth
                    + args.geom_wp_weight * loss_geom)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            size = len(feature)
            batch_sizes[size] = batch_sizes.get(size, 0) + 1

            run_loss += loss.item()
            run_wp += loss_wp.item()
            run_stop += loss_stop.item()
            run_cmd += loss_cmd.item()
            run_cte += loss_cte.item()
            run_head += loss_head.item()
            run_smooth += loss_smooth.item()
            run_geom += loss_geom.item()
            if step % 20 == 0:
                print(f"  ep{epoch} step {step}/{len(train_loader)} "
                      f"loss {run_loss / step:.4f} wp {run_wp / step:.4f} "
                      f"stop {run_stop / step:.4f} cmd {run_cmd / step:.4f} "
                      f"cte {run_cte / step:.4f} head {run_head / step:.4f} "
                      f"smooth {run_smooth / step:.4f} "
                      f"geom {run_geom / step:.4f}", flush=True)

        sched.step()
        ade, fde, stop_acc, cte_mae, cte_corr, head_mae = evaluate(
            model, val_loader, device)
        n = max(len(train_loader), 1)
        writer.add_scalar("train/loss", run_loss / n, epoch)
        writer.add_scalar("train/wp", run_wp / n, epoch)
        writer.add_scalar("train/stop", run_stop / n, epoch)
        writer.add_scalar("train/cmd", run_cmd / n, epoch)
        writer.add_scalar("train/cte", run_cte / n, epoch)
        writer.add_scalar("train/head", run_head / n, epoch)
        writer.add_scalar("train/smooth", run_smooth / n, epoch)
        writer.add_scalar("val/ade", ade, epoch)
        writer.add_scalar("val/fde", fde, epoch)
        writer.add_scalar("val/stop_acc", stop_acc, epoch)
        writer.add_scalar("val/cte_mae", cte_mae, epoch)
        writer.add_scalar("val/cte_corr", cte_corr, epoch)
        writer.add_scalar("val/heading_mae", head_mae, epoch)
        print(f"epoch {epoch}/{args.epochs} {time.time() - t0:.1f}s "
              f"val ADE {ade:.3f} m FDE {fde:.3f} m stop {stop_acc:.3f} "
              f"cte {cte_mae:.3f} m corr {cte_corr:.2f} head {head_mae:.3f} rad",
              flush=True)

        state = model.state_dict()
        ckpt = {
            "state_dict": state,
            "config": config,
            "provenance": {"manifest": manifest, "manifest_sha256": manifest_digest,
                           "state_sha256": state_sha256(state)},
            "val": {"ade": ade, "fde": fde, "stop_acc": stop_acc,
                    "cte_mae": cte_mae, "cte_corr": cte_corr,
                    "heading_mae": head_mae},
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
        "training": {"seed": args.seed, "optimizer_steps": sum(batch_sizes.values()),
                     "batch_sizes": batch_sizes, "initial_weights_sha256": initial_hash.hexdigest(),
                     "learning_rates": learning_rates, "schedule": "cosine_per_epoch",
                     "stop_loss_weight": .5, "stop_positive_bce_weight": 3.0},
    }, indent=2))
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
