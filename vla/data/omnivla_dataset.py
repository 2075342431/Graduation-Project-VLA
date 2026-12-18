"""V4 数据集构建、确定性切分与跨集合泄漏检查。

本模块只负责把已经转换成 ``v4.episode.v1`` 的 Episode 变成可复现的训练/
验证索引，并提供导出 .npz 或远端训练脚本需要的 manifest。旧 Episode 不会
在这里被自动升级；调用方必须先显式迁移或显式传入 ``allow_legacy=True``。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .episode_contract import EpisodeContractError, validate_episode
from .omnivla_contract import (
    DEFAULT_ACTION_INTERVAL_S,
    DEFAULT_TARGET_OFFSET_S,
    OmniVlaSample,
    OmnivlaContractError,
    build_omnivla_samples,
    export_omnivla_sample_npz,
    validate_omnivla_sample,
    validate_sample_batch,
    validate_split_disjointness,
)


class DatasetSplitError(OmnivlaContractError):
    """Raised when train/validation construction violates split isolation."""


@dataclass(frozen=True)
class EpisodeEntry:
    path: Path
    split: str
    trajectory_id: str
    layout_id: str
    success: bool
    instruction: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "split": self.split,
            "trajectory_id": self.trajectory_id,
            "layout_id": self.layout_id,
            "success": self.success,
            "instruction": self.instruction,
        }


def split_digest(path: str | Path) -> str:
    return hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]


def load_episode_manifest(paths: Sequence[str | Path]) -> list[EpisodeEntry]:
    """Validate episodes and return the metadata needed to make a split.

    The split is deterministic at the Episode level. A caller must not put
    frames from the same Episode, trajectory, or layout in both sides.
    """
    entries: list[EpisodeEntry] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw).resolve()
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        verdict = validate_episode(path)
        attrs = verdict.attrs
        entries.append(EpisodeEntry(
            path=path,
            split=str(attrs.get("split", "") or ""),
            trajectory_id=str(attrs.get("trajectory_id", "") or ""),
            layout_id=str(attrs.get("layout_id", "") or ""),
            success=bool(int(attrs.get("success", 0))),
            instruction=str(attrs.get("instruction", "") or attrs.get("instruction_zh", "") or ""),
        ))
    if not entries:
        raise DatasetSplitError("no episode paths were provided")
    return entries


def deterministic_episode_split(
    entries: Sequence[EpisodeEntry],
    *,
    validation_fraction: float = 0.2,
    validation_count: int | None = None,
    group_by: str = "trajectory_id",
    seed: str = "v4",
) -> dict[str, list[EpisodeEntry]]:
    """Partition entries by group, never by frame.

    ``trajectory_id`` is the default isolation unit because several successful
    runs can share a layout while representing different route starts. If a
    group would be split, the function raises instead of silently leaking it.
    """
    if group_by not in {"trajectory_id", "layout_id"}:
        raise DatasetSplitError(
            f"group_by must be trajectory_id or layout_id, got {group_by!r}")
    if not entries:
        raise DatasetSplitError("cannot split an empty episode list")
    groups: dict[str, list[EpisodeEntry]] = {}
    for entry in entries:
        identifier = entry.trajectory_id if group_by == "trajectory_id" else entry.layout_id
        if not identifier:
            raise DatasetSplitError(
                f"episode {entry.path} has no {group_by}; refusing an unsafe split")
        groups.setdefault(identifier, []).append(entry)
    keys = sorted(groups, key=lambda item: hashlib.sha256(
        f"{seed}:{group_by}:{item}".encode("utf-8")).hexdigest())
    if validation_count is not None:
        n_val = max(0, min(int(validation_count), len(keys) - 1)) if len(keys) > 1 else 0
    else:
        if not 0.0 <= float(validation_fraction) < 1.0:
            raise DatasetSplitError("validation_fraction must be in [0, 1)")
        n_val = (int(round(len(keys) * float(validation_fraction)))
                 if len(keys) > 1 else 0)
        n_val = min(max(n_val, 1 if len(keys) > 1 and validation_fraction > 0 else 0), len(keys) - 1)
    validation_keys = set(keys[:n_val])
    train: list[EpisodeEntry] = []
    validation: list[EpisodeEntry] = []
    for key in keys:
        target = validation if key in validation_keys else train
        target.extend(groups[key])
    if not train and len(keys) > 1:
        raise DatasetSplitError("deterministic split produced an empty training set")
    return {"train": train, "val": validation}


def _frame_grid(frame_count: int, stride: int, start: int = 0, limit: int | None = None) -> list[int]:
    if stride <= 0:
        raise ValueError("frame_stride must be positive")
    if start < 0:
        raise ValueError("frame_start must be non-negative")
    values = list(range(start, frame_count, stride))
    if limit is not None:
        if limit <= 0:
            raise ValueError("max_frames must be positive")
        values = values[:limit]
    return values


def build_samples_for_episodes(
    episodes: Iterable[EpisodeEntry | str | Path],
    *,
    frame_stride: int = 24,
    frame_start: int = 0,
    max_frames: int | None = None,
    target_offset_s: float = DEFAULT_TARGET_OFFSET_S,
    action_interval_s: float = DEFAULT_ACTION_INTERVAL_S,
    allow_legacy: bool = False,
    require_success: bool = True,
) -> list[OmniVlaSample]:
    """Create deterministic samples from a finite list of episodes.

    A stride is applied to the observation frame index. The contract itself
    then chooses the first future target frame at or after the configured
    offset; no random frame filtering is used.
    """
    samples: list[OmniVlaSample] = []
    for item in episodes:
        entry = item if isinstance(item, EpisodeEntry) else EpisodeEntry(
            path=Path(item).resolve(), split="", trajectory_id="",
            layout_id="", success=False, instruction="",
        )
        frames = _frame_grid(
            int(validate_episode(entry.path).frames), frame_stride,
            frame_start, max_frames)
        built = build_omnivla_samples(
            entry.path,
            frame_indices=frames,
            target_offset_s=target_offset_s,
            action_interval_s=action_interval_s,
            allow_legacy=allow_legacy,
            require_success=require_success,
            allow_empty=True,
        )
        samples.extend(built)
    return samples


def write_dataset_manifest(
    path: str | Path,
    *,
    train_entries: Sequence[EpisodeEntry],
    val_entries: Sequence[EpisodeEntry],
    train_samples: Sequence[OmniVlaSample],
    val_samples: Sequence[OmniVlaSample],
    options: dict[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "v4.omnivla.dataset.v1",
        "train_episode_paths": [str(entry.path) for entry in train_entries],
        "val_episode_paths": [str(entry.path) for entry in val_entries],
        "train_episodes": [entry.as_dict() for entry in train_entries],
        "val_episodes": [entry.as_dict() for entry in val_entries],
        "train_samples": [validate_omnivla_sample(sample) | {
            "episode_path": sample.episode_path,
            "metadata": sample.metadata,
        } for sample in train_samples],
        "val_samples": [validate_omnivla_sample(sample) | {
            "episode_path": sample.episode_path,
            "metadata": sample.metadata,
        } for sample in val_samples],
        "options": options or {},
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
