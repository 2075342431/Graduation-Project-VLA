"""从 v4.episode.v1 构建确定性 OmniVLA 训练/验证索引和样本包。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.data.omnivla_contract import export_omnivla_sample_npz  # noqa: E402
from vla.data.omnivla_dataset import (  # noqa: E402
    build_samples_for_episodes,
    deterministic_episode_split,
    load_episode_manifest,
    validate_split_disjointness,
    write_dataset_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-count", type=int, default=1)
    parser.add_argument("--group-by", choices=("trajectory_id", "layout_id"), default="trajectory_id")
    parser.add_argument("--seed", default="v4")
    parser.add_argument("--frame-stride", type=int, default=24)
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--allow-legacy", action="store_true")
    parser.add_argument("--include-failed", action="store_true")
    parser.add_argument("--allow-shared-layout", action="store_true",
                        help="permit a trajectory-held-out smoke split inside one layout; not a cross-layout generalization test")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    entries = load_episode_manifest(args.episodes)
    split = deterministic_episode_split(
        entries, validation_count=args.validation_count, group_by=args.group_by, seed=args.seed)
    train = build_samples_for_episodes(
        split["train"], frame_stride=args.frame_stride, max_frames=args.max_frames,
        allow_legacy=args.allow_legacy, require_success=not args.include_failed)
    val = build_samples_for_episodes(
        split["val"], frame_stride=args.frame_stride, max_frames=args.max_frames,
        allow_legacy=args.allow_legacy, require_success=not args.include_failed)
    for sample in train:
        sample.metadata["split"] = "train"
    for sample in val:
        sample.metadata["split"] = "val"
    summary = validate_split_disjointness(
        train, val, check_layout=not args.allow_shared_layout)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "dataset_manifest.json"
    write_dataset_manifest(
        manifest, train_entries=split["train"], val_entries=split["val"],
        train_samples=train, val_samples=val,
        options={
            "frame_stride": args.frame_stride, "max_frames": args.max_frames,
            "validation_count": args.validation_count, "group_by": args.group_by,
            "seed": args.seed, "allow_legacy": args.allow_legacy,
            "allow_shared_layout": args.allow_shared_layout,
        })
    exported = 0
    if not args.no_export:
        for split_name, samples in (("train", train), ("val", val)):
            destination = args.output_dir / "samples" / split_name
            destination.mkdir(parents=True, exist_ok=True)
            for index, sample in enumerate(samples):
                stem = f"{index:04d}_frame_{sample.frame_index:05d}_target_{sample.target_frame_index:05d}"
                export_omnivla_sample_npz(sample, destination / f"{stem}.npz")
                exported += 1
    summary = {
        **summary,
        "train_samples": len(train),
        "val_samples": len(val),
        "exported_npz": exported,
        "manifest": str(manifest),
        "note": ("split isolation is by trajectory_id; shared layout is permitted for this smoke split only"
                 if args.allow_shared_layout else
                 "split isolation is by trajectory_id and layout"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
