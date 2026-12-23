"""V4 OmniVLA 小批量真实数据训练入口。

该脚本在远端 ``data/omnivla`` 工作目录、omnivla Miniconda 环境中运行。
输入必须是由 v4.episode.v1 导出的 ``v4.omnivla.sample.v1`` .npz 文件。
当前适配器使用 OmniVLA 原生双图输入：当前前视图 + 目标前视图；左右后相机
仍由样本契约携带有效性信息，但不伪称已进入 ``num_images_in_input=2``。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

from load import r, root


def _sample_dict(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "instruction", "goal_pose", "actions", "camera_validity",
            "camera_names", "current_front_jpeg", "target_front_jpeg",
            "episode_path", "frame_index", "target_frame_index", "metadata_json",
        }
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        names = tuple(str(name) for name in archive["camera_names"].tolist())
        if names != ("front", "left", "right", "rear"):
            raise ValueError(f"{path}: unexpected camera order {names}")
        validity = np.asarray(archive["camera_validity"], dtype=bool)
        if validity.shape != (4,) or not bool(validity[0]):
            raise ValueError(f"{path}: front camera must be valid and four masks required")
        goal_pose = np.asarray(archive["goal_pose"], dtype=np.float32)
        actions = np.asarray(archive["actions"], dtype=np.float32)
        if goal_pose.shape != (4,) or actions.shape != (8, 4):
            raise ValueError(f"{path}: goal_pose/actions shape mismatch")
        if not np.isfinite(goal_pose).all() or not np.isfinite(actions).all():
            raise ValueError(f"{path}: non-finite goal_pose/actions")
        metadata = json.loads(str(archive["metadata_json"].item()))
        current = Image.open(io.BytesIO(archive["current_front_jpeg"].tobytes())).convert("RGB")
        target = Image.open(io.BytesIO(archive["target_front_jpeg"].tobytes())).convert("RGB")
        return {
            "path": str(path),
            "instruction": str(archive["instruction"].item()),
            "goal_pose": goal_pose,
            "actions": actions,
            "camera_validity": validity.astype(bool).tolist(),
            "current": current,
            "target": target,
            "metadata": metadata,
        }


def _load_split(directory: Path) -> list[dict]:
    files = sorted(directory.glob("*.npz"))
    if not files:
        raise ValueError(f"no .npz samples in {directory}")
    return [_sample_dict(path) for path in files]


def _check_leakage(train: list[dict], val: list[dict], *, allow_shared_layout: bool = False) -> None:
    fields = ["episode_path", "trajectory_id"]
    if not allow_shared_layout:
        fields.append("layout_id")
    for field in fields:
        def value(item):
            if field == "episode_path":
                return str(item["metadata"].get("source_episode_path", "")) or item["path"]
            return str(item["metadata"].get(field, ""))
        overlap = {value(item) for item in train if value(item)} & {
            value(item) for item in val if value(item)
        }
        if overlap:
            raise ValueError(f"train/validation leakage in {field}: {sorted(overlap)}")


def _setup_model(rank: int):
    r.satellite = False
    r.pose_goal = False
    r.image_goal = True
    r.lan_prompt = False
    cfg = r.InferenceConfig()
    cfg.vla_path = str(root / "omnivla-original")
    vla, head, projector, device, patches, tokenizer, processor = r.define_model(cfg)
    for module in (vla, head, projector):
        module.eval().requires_grad_(False)
    try:
        from adapters_v4 import attach
    except ImportError:
        from adapters import attach
    mods = attach(vla, head, rank=rank)
    trainable = [parameter for parameter in mods.parameters() if parameter.requires_grad]
    blank = Image.new("RGB", (224, 224))
    model = r.Inference(".", "xxxx", None, 0, blank, tokenizer, processor)

    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(r.Inference.run_forward_pass))
    if source.count("torch.no_grad()") != 2:
        raise RuntimeError("unexpected upstream run_forward_pass no_grad layout")
    exec(source.replace("torch.no_grad()", "__import__('contextlib').nullcontext()"), r.__dict__)
    return cfg, mods, trainable, model, vla, head, projector, device, patches, tokenizer, processor


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-shared-layout", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    train = _load_split(args.train_dir)
    val = _load_split(args.val_dir)
    _check_leakage(train, val, allow_shared_layout=args.allow_shared_layout)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dataset_split.json").write_text(json.dumps({
        "train": [item["path"] for item in train],
        "val": [item["path"] for item in val],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    (cfg, mods, trainable, model, vla, head, projector, device,
     patches, tokenizer, processor) = _setup_model(args.rank)
    optimizer = r.torch.optim.AdamW(trainable, lr=args.lr)
    metrics = []
    torch = r.torch
    train_order = list(range(len(train)))
    random.Random(args.seed).shuffle(train_order)

    def build(item, selection=False):
        batch = model.data_transformer_omnivla(
            item["current"], item["instruction"], item["target"],
            item["goal_pose"], r.PurePromptBuilder, tokenizer, processor)
        batch["actions"] = torch.from_numpy(item["actions"].copy()).unsqueeze(0).to(device).to(torch.bfloat16)
        return batch

    def forward(batch, labels, selection=False):
        predicted, _ = r.run_forward_pass(
            model, vla, head, None, projector, batch, tokenizer, device,
            True, False, False, patches, False, mode="train",
        )
        return predicted[0].float(), labels.to(device).float()

    @torch.no_grad()
    def evaluate():
        vla.eval()
        head.eval()
        losses = []
        for start in range(0, len(val), args.batch_size):
            for item in val[start:start + args.batch_size]:
                batch = build(item)
                prediction, target = forward(batch, torch.from_numpy(item["actions"].copy()).unsqueeze(0), selection=True)
                losses.append(float((prediction - target).abs().mean().detach().cpu()))
        return sum(losses) / len(losses), len(losses)

    best = math.inf
    for epoch in range(args.epochs):
        vla.train()
        head.train()
        for start in range(0, len(train), args.batch_size):
            items = [train[index] for index in train_order[start:start + args.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for item in items:
                batch = build(item)
                prediction, target = forward(batch, torch.from_numpy(item["actions"].copy()).unsqueeze(0))
                losses.append((prediction - target).abs().mean())
            loss = torch.stack(losses).mean()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            metrics.append({
                "epoch": epoch + 1,
                "train_loss": float(loss.detach().cpu()),
                "grad_norm": float(grad_norm.detach().cpu()),
                "batch_size": len(items),
            })
        val_loss, val_count = evaluate()
        metrics.append({
            "epoch": epoch + 1,
            "val_l1_loss": val_loss,
            "val_samples": val_count,
        })
        state = {"epoch": epoch + 1, "rank": args.rank, "mods": mods.state_dict()}
        torch.save(state, args.output / "last.pt")
        if val_loss < best:
            best = val_loss
            torch.save(state, args.output / "best.pt")
    report = {
        "status": "ok",
        "schema_version": "v4.omnivla.train.v1",
        "train_samples": len(train),
        "val_samples": len(val),
        "model": str(cfg.vla_path),
        "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
        "epochs": args.epochs,
        "best_val_l1_loss": best,
        "metrics": metrics,
        "checkpoint_best": str(args.output / "best.pt"),
        "checkpoint_last": str(args.output / "last.pt"),
        "note": "real-model interface smoke on migrated legacy V8 episodes; not a generalization result",
        "split_scope": ("trajectory-held-out, shared layout (smoke only)"
                        if args.allow_shared_layout else "episode/trajectory/layout separated"),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"V4_TRAIN_OK {args.output / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
