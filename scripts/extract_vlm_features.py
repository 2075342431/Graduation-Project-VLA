"""Extract frozen Qwen3-VL features for every recorded episode.

    scripts/extract_vlm_features.sh --data data/episodes --out data/vlm_features/qwen3vl2b

Each cache stores `feat [T,tokens,D]` float16, frame identity and encoder metadata.
Identical caches are reused. Existing artifacts with conflicting identities fail.
"""

from __future__ import annotations

import argparse
import fcntl
import tempfile
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.backbones.qwen3vl import DEFAULT_MODEL, Qwen3VLBackbone  # noqa: E402
from vla.data.artifacts import ARTIFACT_VERSION, cache_metadata, encoder_metadata, feature_sha256, verify_cache
from vla.data.episode_dataset import list_episodes  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/episodes")
    ap.add_argument("--out", default="data/vlm_features/qwen3vl2b")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-edge", type=int, default=448)
    ap.add_argument("--pooling", default="last_token")
    ap.add_argument("--pool-grid", type=int, default=8,
                    help="pooling=spatial 时图像 token 池化到 pool_grid^2 格")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条 episode，便于冒烟")
    ap.add_argument("--match", default="", help="只处理路径包含该子串的 episode")
    return ap.parse_args()


def output_path(out_root, data_root, episode_path):
    rel = Path(episode_path).resolve().relative_to(Path(data_root).resolve())
    return out_root / rel


def decode_jpeg(buf):
    return Image.open(io.BytesIO(bytes(buf))).convert("RGB")


def write_manifest(out_root, entry):
    path = out_root / "manifest.json"
    with (out_root / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else {"files": {}}
        if path.exists() and data.get("artifact_version") != ARTIFACT_VERSION:
            raise ValueError(f"不支持的缓存清单 {path}")
        data["artifact_version"] = ARTIFACT_VERSION
        data.setdefault("files", {})[entry["file"]] = entry
        data["updated_at"] = datetime.now().isoformat(timespec="seconds")
        with tempfile.NamedTemporaryFile(mode="w", dir=out_root, delete=False) as pending:
            temp = Path(pending.name)
            try:
                json.dump(data, pending, ensure_ascii=False, indent=2)
                pending.flush()
                os.fchmod(pending.fileno(), 0o644)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)

def main():
    args = parse_args()
    data_root = Path(args.data)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError(f"{manifest}: 保留原清单，请为新实验选择不同的 --out")
    episodes = list_episodes(data_root)
    if args.match:
        episodes = [p for p in episodes if args.match in str(p)]
    if args.limit:
        episodes = episodes[:args.limit]
    if not episodes:
        raise SystemExit(f"no .h5 episodes under {data_root}")

    print(f"loading {args.model} (max_edge={args.max_edge}, pooling={args.pooling})",
          flush=True)
    backbone = Qwen3VLBackbone(
        model_path=args.model, max_edge=args.max_edge, pooling=args.pooling,
        pool_grid=args.pool_grid, device=args.device, revision=args.revision, attn=args.attn,
    )
    print(f"feature_dim={backbone.feature_dim} num_tokens={backbone.num_tokens}",
          flush=True)
    encoder = encoder_metadata(model=args.model, revision=args.revision, max_edge=args.max_edge,
                               pooling=args.pooling, pool_grid=args.pool_grid, attn=args.attn,
                               feature_dim=backbone.feature_dim)

    done = skipped = frames_done = 0
    t_start = time.time()
    for ep_i, ep_path in enumerate(episodes, 1):
        ep_path = Path(ep_path)
        dst = output_path(out_root, data_root, ep_path)
        with h5py.File(ep_path, "r") as src:
            if "rgb_jpeg" not in src or "t" not in src:
                print(f"skip {ep_path}: missing rgb_jpeg/t", flush=True)
                skipped += 1
                continue
            total = len(src["rgb_jpeg"])
            if total == 0:
                skipped += 1
                continue
            times = np.asarray(src["t"], dtype=np.float64)
            identity = cache_metadata(src, ep_path, encoder)
            entry = dict(identity, file=str(dst.relative_to(out_root)), source=str(ep_path), frames=total)
            if dst.exists():
                with h5py.File(dst, "r") as cached:
                    if cached.attrs.get("artifact_version") != ARTIFACT_VERSION:
                        raise ValueError(f"{dst}: 历史缓存请保留，并为新实验选择不同的 --out")
                    verify_cache(cached, src, identity, dst)
                    entry["feature_sha256"] = str(cached.attrs["feature_sha256"])
                if not args.overwrite:
                    write_manifest(out_root, entry)
                    skipped += 1
                    continue
            instruction = identity["instruction"]
            instruction_zh = str(src.attrs.get("instruction_zh", ""))
            attrs = {k: src.attrs.get(k) for k in (
                "layout_id", "layout_json", "layout_seed", "split", "trajectory_id",
                "lighting_id", "scene", "task_name", "task_type", "target",
            )}
            feats = np.empty((total, backbone.num_tokens, backbone.feature_dim),
                             dtype=np.float16)

            dst.parent.mkdir(parents=True, exist_ok=True)
            t_ep = time.time()
            for i in range(total):
                feats[i] = backbone.encode(decode_jpeg(src["rgb_jpeg"][i]), instruction)
                frames_done += 1
                if (i + 1) % 50 == 0 or i + 1 == total:
                    elapsed = time.time() - t_ep
                    fps = (i + 1) / max(elapsed, 1e-6)
                    eta = (total - i - 1) / max(fps, 1e-6)
                    print(f"[{ep_i}/{len(episodes)}] {ep_path.name} "
                          f"{i + 1}/{total} frames {fps:.1f} fps eta {eta:.0f}s",
                          flush=True)

        entry["feature_sha256"] = feature_sha256(feats)
        with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp") as pending:
            tmp = Path(pending.name)
            with h5py.File(tmp, "w") as f:
                f.create_dataset("feat", data=feats)
                f.create_dataset("t", data=times[:total])
                f.create_dataset("frame_idx", data=np.arange(total, dtype=np.int32))
                f.attrs.update(identity, feature_sha256=entry["feature_sha256"])
                f.attrs["instruction_zh"] = instruction_zh
                f.attrs["dtype"] = "float16"
                f.attrs["num_frames"] = int(total)
                for key, value in attrs.items():
                    if value is not None:
                        f.attrs[key] = value
            os.fchmod(pending.fileno(), 0o644)
            # A concurrent writer cannot replace an existing artifact implicitly.
            if args.overwrite and dst.exists():
                with h5py.File(dst, "r") as previous, h5py.File(ep_path, "r") as src:
                    verify_cache(previous, src, identity, dst)
                # Keep the file managed by NamedTemporaryFile linked until it closes.
                hardlink = tmp.with_suffix(".publish")
                hardlink.hardlink_to(tmp)
                try:
                    hardlink.replace(dst)
                finally:
                    hardlink.unlink(missing_ok=True)
            else:
                dst.hardlink_to(tmp)
        done += 1
        write_manifest(out_root, entry)

    elapsed = time.time() - t_start
    print(f"done: {done} extracted, {skipped} skipped, {frames_done} frames, "
          f"{elapsed:.0f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
