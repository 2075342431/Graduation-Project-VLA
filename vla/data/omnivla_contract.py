"""V4 episode 到 OmniVLA 8×4 动作样本的统一契约。

该模块把采集数据的未来轨迹转换成 OmniVLA 动作头需要的监督标签，并明确
坐标系、时间间隔、归一化单位与目标图来源，避免训练脚本各自解释字段。
模块顶层只依赖 NumPy；读取 HDF5 的函数才延迟导入 h5py，因此远端推理环境
可以直接读取打包后的 ``.npz`` 样本完成接口验证。

约定：

* 车体坐标：``x`` 前向，``y`` 左向，``yaw`` 逆时针为正；
* 动作块：8 个未来路点，每点 ``(x, y, cos(dyaw), sin(dyaw))``；
* 位置单位：归一化到 0.1 m/格；
* 采样间隔：默认 0.4 s；
* 目标姿态：同样以车体前左坐标、0.1 m/格和相对朝向表示。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


OMNIVLA_SAMPLE_SCHEMA_VERSION = "v4.omnivla.sample.v1"
OMNIVLA_EPISODE_SCHEMA_VERSION = "v4.episode.v1"
OMNIVLA_HORIZON = 8
OMNIVLA_ACTION_DIM = 4
DEFAULT_WAYPOINT_SPACING_M = 0.1
DEFAULT_ACTION_INTERVAL_S = 0.4
DEFAULT_TARGET_OFFSET_S = 4.0
DEFAULT_GOAL_CLIP_M = 30.0
CAMERA_NAMES = ("front", "left", "right", "rear")


class OmnivlaContractError(ValueError):
    """Raised when an OmniVLA sample violates the V4 training contract."""


def _finite_float_array(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape:
        raise OmnivlaContractError(
            f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise OmnivlaContractError(f"{name} contains non-finite values")
    return array.copy()


def _validate_unit_cosine_pair(array: np.ndarray, name: str) -> None:
    norm = np.sqrt(array[..., 2] ** 2 + array[..., 3] ** 2)
    if not np.allclose(norm, 1.0, atol=1.5e-3, rtol=0.0):
        raise OmnivlaContractError(
            f"{name} cosine/sine columns must form unit vectors")


def _positive_number(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise OmnivlaContractError(f"{name} must be finite and positive")
    return number


def _normalise_camera_validity(value: Any, name: str) -> dict[str, bool]:
    if not isinstance(value, Mapping):
        raise OmnivlaContractError(f"{name} must be a mapping")
    missing = [camera for camera in CAMERA_NAMES if camera not in value]
    extra = [camera for camera in value if camera not in CAMERA_NAMES]
    if missing or extra:
        raise OmnivlaContractError(
            f"{name} must contain exactly {CAMERA_NAMES}; missing={missing}, extra={extra}")
    normalised = {camera: bool(value[camera]) for camera in CAMERA_NAMES}
    if not normalised["front"]:
        raise OmnivlaContractError(f"{name}.front must be valid for an OmniVLA sample")
    return normalised


def _frame_index(name: str, value: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise OmnivlaContractError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if result < 0:
        raise OmnivlaContractError(f"{name} must be non-negative, got {result}")
    return result


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class OmniVlaSample:
    """一条可追溯的 OmniVLA 监督样本。"""

    episode_path: str
    frame_index: int
    target_frame_index: int
    instruction: str
    goal_pose: np.ndarray
    actions: np.ndarray
    camera_validity: dict[str, bool]
    target_camera_validity: dict[str, bool]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.episode_path, str) or not self.episode_path.strip():
            raise OmnivlaContractError("episode_path must be a non-empty string")
        frame_index = _frame_index("frame_index", self.frame_index)
        target_frame_index = _frame_index("target_frame_index", self.target_frame_index)
        if target_frame_index < frame_index:
            raise OmnivlaContractError(
                "target_frame_index must not precede frame_index")
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise OmnivlaContractError("instruction must be a non-empty string")
        goal_pose = _finite_float_array("goal_pose", self.goal_pose, (OMNIVLA_ACTION_DIM,))
        actions = _finite_float_array(
            "actions", self.actions, (OMNIVLA_HORIZON, OMNIVLA_ACTION_DIM))
        _validate_unit_cosine_pair(goal_pose, "goal_pose")
        _validate_unit_cosine_pair(actions, "actions")
        camera_validity = _normalise_camera_validity(
            self.camera_validity, "camera_validity")
        target_camera_validity = _normalise_camera_validity(
            self.target_camera_validity, "target_camera_validity")
        goal_pose.setflags(write=False)
        actions.setflags(write=False)
        object.__setattr__(self, "frame_index", frame_index)
        object.__setattr__(self, "target_frame_index", target_frame_index)
        object.__setattr__(self, "goal_pose", goal_pose)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "camera_validity", camera_validity)
        object.__setattr__(self, "target_camera_validity", target_camera_validity)
        object.__setattr__(self, "metadata", dict(self.metadata))


def validate_omnivla_sample(sample: OmniVlaSample) -> dict[str, Any]:
    """Re-check an existing sample and return a compact summary."""
    if not isinstance(sample, OmniVlaSample):
        raise OmnivlaContractError("sample must be an OmniVlaSample")
    actions = _finite_float_array(
        "actions", sample.actions, (OMNIVLA_HORIZON, OMNIVLA_ACTION_DIM))
    goal_pose = _finite_float_array("goal_pose", sample.goal_pose, (OMNIVLA_ACTION_DIM,))
    _validate_unit_cosine_pair(actions, "actions")
    _validate_unit_cosine_pair(goal_pose, "goal_pose")
    camera_validity = _normalise_camera_validity(
        sample.camera_validity, "camera_validity")
    target_camera_validity = _normalise_camera_validity(
        sample.target_camera_validity, "target_camera_validity")
    _frame_index("frame_index", sample.frame_index)
    _frame_index("target_frame_index", sample.target_frame_index)
    if sample.target_frame_index < sample.frame_index:
        raise OmnivlaContractError("target_frame_index must not precede frame_index")
    if not isinstance(sample.instruction, str) or not sample.instruction.strip():
        raise OmnivlaContractError("instruction must be a non-empty string")
    return {
        "schema_version": OMNIVLA_SAMPLE_SCHEMA_VERSION,
        "actions_shape": list(actions.shape),
        "goal_pose_shape": list(goal_pose.shape),
        "frame_index": sample.frame_index,
        "target_frame_index": sample.target_frame_index,
        "camera_validity": camera_validity,
        "target_camera_validity": target_camera_validity,
    }


def validate_sample_batch(
    samples: Iterable[OmniVlaSample],
    *,
    expected_split: str | None = None,
    check_split_leakage: bool = True,
) -> dict[str, Any]:
    """Validate all samples and reject episode/layout leakage across splits."""
    items = list(samples)
    if not items:
        raise OmnivlaContractError("sample batch must not be empty")
    for sample in items:
        validate_omnivla_sample(sample)
    actions = np.stack([sample.actions for sample in items], axis=0)
    goal_pose = np.stack([sample.goal_pose for sample in items], axis=0)
    if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(goal_pose)):
        raise OmnivlaContractError("sample batch contains non-finite values")

    splits: set[str] = set()
    for sample in items:
        split = str(sample.metadata.get("split", ""))
        splits.add(split)
        if expected_split is not None and split != expected_split:
            raise OmnivlaContractError(
                f"split mismatch: expected {expected_split!r}, got {split!r}")

    if check_split_leakage:
        groups = {"episode": {}, "trajectory": {}, "layout": {}}
        for sample in items:
            split = str(sample.metadata.get("split", ""))
            values = {
                "episode": sample.episode_path,
                "trajectory": str(sample.metadata.get("trajectory_id", "")),
                "layout": str(sample.metadata.get("layout_id", "")),
            }
            for kind, identifier in values.items():
                if not identifier:
                    continue
                previous = groups[kind].get(identifier)
                if previous is not None and previous != split:
                    raise OmnivlaContractError(
                        f"{kind} split leakage for {identifier!r}: {previous!r} vs {split!r}")
                groups[kind][identifier] = split

    return {
        "count": len(items),
        "actions_shape": list(actions.shape),
        "goal_pose_shape": list(goal_pose.shape),
        "splits": sorted(splits),
        "camera_validity": {
            camera: sum(sample.camera_validity[camera] for sample in items)
            for camera in CAMERA_NAMES
        },
    }


def validate_split_disjointness(
    train: Sequence[OmniVlaSample],
    val: Sequence[OmniVlaSample],
    *,
    check_layout: bool = True,
) -> dict[str, Any]:
    """Validate both splits and reject leakage between them.

    A per-split batch check cannot detect that the same Episode, trajectory or
    layout appears in both train and validation. Training entry points must
    call this joint check before accepting a dataset split.
    """
    if not train or not val:
        raise OmnivlaContractError(
            "both train and validation sample sets must be non-empty")
    validate_sample_batch(train, expected_split="train")
    validate_sample_batch(val, expected_split="val")
    fields = ["episode_path", "trajectory_id"]
    if check_layout:
        fields.append("layout_id")
    overlaps: dict[str, list[str]] = {}
    for field in fields:
        def values(samples):
            result = set()
            for sample in samples:
                value = (sample.episode_path if field == "episode_path"
                         else sample.metadata.get(field, ""))
                if value:
                    result.add(str(value))
            return result
        overlap = sorted(values(train).intersection(values(val)))
        if overlap:
            overlaps[field] = overlap
    if overlaps:
        raise OmnivlaContractError(f"train/validation leakage: {overlaps}")
    return {
        "train_count": len(train),
        "val_count": len(val),
        "train_episodes": sorted({sample.episode_path for sample in train}),
        "val_episodes": sorted({sample.episode_path for sample in val}),
        "checked": fields,
    }


def _coerce_episode(source: Any):
    if isinstance(source, (str, Path)):
        from .episode_contract import load_episode

        return load_episode(source, include_images=False)
    required = ("t", "odom", "attrs", "validation", "camera_validity")
    missing = [name for name in required if not hasattr(source, name)]
    if missing:
        raise OmnivlaContractError(
            f"episode source must be a path or EpisodeData; missing {missing}")
    return source


def _camera_masks_at(episode: Any, frame_index: int) -> dict[str, bool]:
    masks = episode.camera_validity
    return {
        camera: bool(masks[camera][frame_index]) if camera in masks else False
        for camera in CAMERA_NAMES
    }


def _nearest_target_index(times: np.ndarray, frame_index: int, target_offset_s: float) -> int | None:
    target_time = float(times[frame_index]) + target_offset_s
    if target_time > float(times[-1]) + 1e-9:
        return None
    index = int(np.searchsorted(times, target_time, side="left"))
    if index >= len(times):
        return None
    if index <= frame_index:
        return None
    return index


def build_omnivla_samples(
    source: Any,
    *,
    frame_indices: Sequence[int] | None = None,
    target_frame_index: int | None = None,
    target_offset_s: float = DEFAULT_TARGET_OFFSET_S,
    action_interval_s: float = DEFAULT_ACTION_INTERVAL_S,
    waypoint_spacing_m: float = DEFAULT_WAYPOINT_SPACING_M,
    goal_clip_m: float = DEFAULT_GOAL_CLIP_M,
    allow_legacy: bool = False,
    require_success: bool = False,
    allow_empty: bool = False,
) -> list[OmniVlaSample]:
    """Build deterministic 8×4 OmniVLA samples from one V4 episode.

    Target frames are selected either by an explicit ``target_frame_index`` or
    by ``target_offset_s`` using the first image timestamp at or after the
    requested offset. The function never randomly chooses target frames.
    """
    episode = _coerce_episode(source)
    validation = episode.validation
    if validation.legacy:
        if not allow_legacy:
            raise OmnivlaContractError(
                "legacy episode has no v4.episode.v1 schema; pass allow_legacy=True only for explicit compatibility work")
    elif validation.schema_version != OMNIVLA_EPISODE_SCHEMA_VERSION:
        raise OmnivlaContractError(
            f"unsupported episode schema_version: {validation.schema_version}")

    attrs = episode.attrs
    if require_success and int(attrs.get("success", 0)) != 1:
        return []
    instruction = str(attrs.get("instruction", "")).strip()
    if not instruction:
        instruction = str(attrs.get("instruction_zh", "")).strip()
    if not instruction:
        raise OmnivlaContractError("episode has no usable instruction text")

    interval = _positive_number("action_interval_s", action_interval_s)
    spacing = _positive_number("waypoint_spacing_m", waypoint_spacing_m)
    clip_distance = _positive_number("goal_clip_m", goal_clip_m)
    if target_frame_index is None:
        offset = _positive_number("target_offset_s", target_offset_s)
    else:
        offset = float(target_offset_s)
        target_frame_index = _frame_index("target_frame_index", target_frame_index)

    times = np.asarray(episode.t, dtype=np.float64)
    odom = np.asarray(episode.odom, dtype=np.float64)
    if len(times) == 0 or len(odom) < 2:
        if allow_empty:
            return []
        raise OmnivlaContractError("episode has no usable times/odometry")
    if target_frame_index is not None and target_frame_index >= len(times):
        raise OmnivlaContractError(
            f"target_frame_index {target_frame_index} out of range for {len(times)} frames")

    if frame_indices is None:
        candidates = list(range(len(times)))
    else:
        candidates = [_frame_index("frame_indices", value) for value in frame_indices]
        for value in candidates:
            if value >= len(times):
                raise OmnivlaContractError(
                    f"frame index {value} out of range for {len(times)} frames")

    from .episode_contract import interpolate_pose, world_to_ego

    odom_times = odom[:, 0]
    yaw_unwrapped = np.unwrap(odom[:, 3])
    odom_valid = getattr(episode, "odom_valid", None)
    horizon_times_offset = np.arange(1, OMNIVLA_HORIZON + 1, dtype=np.float64) * interval

    samples: list[OmniVlaSample] = []
    for frame_index in candidates:
        frame_time = float(times[frame_index])
        if frame_time < float(odom_times[0]) - 1e-9 or frame_time > float(odom_times[-1]) + 1e-9:
            continue
        if odom_valid is not None and not bool(odom_valid[frame_index]):
            continue
        current_validity = _camera_masks_at(episode, frame_index)
        if not current_validity["front"]:
            continue

        horizon_times = frame_time + horizon_times_offset
        if horizon_times[-1] > float(times[-1]) + 1e-9:
            continue
        if horizon_times[-1] > float(odom_times[-1]) + 1e-9:
            continue

        if target_frame_index is not None:
            selected_target = target_frame_index
            if float(times[selected_target]) < frame_time - 1e-9 or selected_target < frame_index:
                continue
        else:
            selected_target = _nearest_target_index(times, frame_index, offset)
            if selected_target is None:
                continue
        target_validity = _camera_masks_at(episode, selected_target)
        if not target_validity["front"]:
            continue

        x, y, yaw, _ = interpolate_pose(odom, yaw_unwrapped, frame_time)
        actions = np.empty((OMNIVLA_HORIZON, OMNIVLA_ACTION_DIM), dtype=np.float32)
        for horizon_index, future_time in enumerate(horizon_times):
            future_x, future_y, future_yaw, _ = interpolate_pose(
                odom, yaw_unwrapped, float(future_time))
            ego_x, ego_y = world_to_ego(x, y, yaw, future_x, future_y)
            delta_yaw = _wrap_angle(future_yaw - yaw)
            actions[horizon_index] = (
                ego_x / spacing,
                ego_y / spacing,
                math.cos(delta_yaw),
                math.sin(delta_yaw),
            )

        target_time = float(times[selected_target])
        target_x, target_y, target_yaw, _ = interpolate_pose(
            odom, yaw_unwrapped, target_time)
        goal_x, goal_y = world_to_ego(x, y, yaw, target_x, target_y)
        goal_distance = math.hypot(goal_x, goal_y)
        if goal_distance > clip_distance:
            scale = clip_distance / goal_distance
            goal_x *= scale
            goal_y *= scale
        goal_delta_yaw = _wrap_angle(target_yaw - yaw)
        goal_pose = np.array(
            [
                goal_x / spacing,
                goal_y / spacing,
                math.cos(goal_delta_yaw),
                math.sin(goal_delta_yaw),
            ],
            dtype=np.float32,
        )

        metadata = {
            "schema_version": OMNIVLA_SAMPLE_SCHEMA_VERSION,
            "source_schema_version": validation.schema_version,
            "split": str(attrs.get("split", "")),
            "scene": str(attrs.get("scene", "")),
            "scene_family": str(attrs.get("scene_family", "")),
            "layout_id": str(attrs.get("layout_id", "")),
            "trajectory_id": str(attrs.get("trajectory_id", "")),
            "target": str(attrs.get("target", "")),
            "task_name": str(attrs.get("task_name", "")),
            "task_type": str(attrs.get("task_type", "")),
            "instruction_template_id": str(attrs.get("instruction_template_id", "")),
            "success": int(attrs.get("success", 0)),
            "status": str(attrs.get("status", "")),
            "observation_time": frame_time,
            "target_time": target_time,
            "future_times": [float(value) for value in horizon_times],
            "action_interval_s": interval,
            "waypoint_spacing_m": spacing,
            "goal_clip_m": clip_distance,
            "goal_pose_frame": "base_link_forward_left",
            "action_frame": "base_link_forward_left",
        }
        samples.append(
            OmniVlaSample(
                episode_path=str(episode.path),
                frame_index=frame_index,
                target_frame_index=selected_target,
                instruction=instruction,
                goal_pose=goal_pose,
                actions=actions,
                camera_validity=current_validity,
                target_camera_validity=target_validity,
                metadata=metadata,
            )
        )

    if not samples and not allow_empty:
        raise OmnivlaContractError("no valid OmniVLA samples could be built")
    return samples


def _camera_dataset_name(side: str, camera: str) -> str:
    if camera == "front":
        return "rgb_jpeg"
    return f"camera_{camera}_jpeg"


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def export_omnivla_sample_npz(
    sample: OmniVlaSample,
    output_path: str | Path,
    *,
    allow_legacy: bool = False,
) -> Path:
    """Write one validated sample and its camera JPEGs as an ``.npz`` bundle."""
    validate_omnivla_sample(sample)
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise OmnivlaContractError("exporting an .npz sample requires h5py") from exc

    source = Path(sample.episode_path)
    with h5py.File(source, "r") as f:
        schema = f.attrs.get("schema_version", "")
        if isinstance(schema, bytes):
            schema = schema.decode("utf-8", errors="replace")
        schema = str(schema or "")
        if schema != OMNIVLA_EPISODE_SCHEMA_VERSION and not allow_legacy:
            raise OmnivlaContractError(
                "exporting requires a v4.episode.v1 episode; pass allow_legacy=True only for explicit compatibility work")
        frames = len(f["t"])
        if sample.frame_index >= frames or sample.target_frame_index >= frames:
            raise OmnivlaContractError("sample frame index out of range for its episode")

        def stored_mask(camera: str) -> np.ndarray:
            if camera == "front":
                if "camera_valid" not in f:
                    return np.ones(frames, dtype=bool)
                return np.asarray(f["camera_valid"], dtype=bool)
            key = f"camera_{camera}_valid"
            if key not in f:
                return np.zeros(frames, dtype=bool)
            return np.asarray(f[key], dtype=bool)

        for camera in CAMERA_NAMES:
            mask = stored_mask(camera)
            if bool(mask[sample.frame_index]) != sample.camera_validity[camera]:
                raise OmnivlaContractError(
                    f"camera_validity for {camera} does not match the source episode")
            if bool(mask[sample.target_frame_index]) != sample.target_camera_validity[camera]:
                raise OmnivlaContractError(
                    f"target_camera_validity for {camera} does not match the source episode")

        image_arrays: dict[str, np.ndarray] = {}
        for side, index, validity in (
            ("current", sample.frame_index, sample.camera_validity),
            ("target", sample.target_frame_index, sample.target_camera_validity),
        ):
            for camera in CAMERA_NAMES:
                key = f"{side}_{camera}_jpeg"
                if not validity[camera]:
                    image_arrays[key] = np.zeros((0,), dtype=np.uint8)
                    continue
                dataset_name = _camera_dataset_name(side, camera)
                if dataset_name not in f:
                    raise OmnivlaContractError(
                        f"source episode is missing {dataset_name} for a valid {side} {camera} camera")
                raw = bytes(f[dataset_name][index])
                if not raw:
                    raise OmnivlaContractError(
                        f"source episode has empty JPEG bytes for {side} {camera} at frame {index}")
                image_arrays[key] = np.frombuffer(raw, dtype=np.uint8).copy()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        schema_version=np.asarray(OMNIVLA_SAMPLE_SCHEMA_VERSION),
        episode_path=np.asarray(sample.episode_path),
        instruction=np.asarray(sample.instruction),
        frame_index=np.asarray(sample.frame_index, dtype=np.int64),
        target_frame_index=np.asarray(sample.target_frame_index, dtype=np.int64),
        goal_pose=sample.goal_pose,
        actions=sample.actions,
        camera_names=np.asarray(CAMERA_NAMES),
        camera_validity=np.asarray(
            [sample.camera_validity[camera] for camera in CAMERA_NAMES], dtype=bool),
        target_camera_validity=np.asarray(
            [sample.target_camera_validity[camera] for camera in CAMERA_NAMES], dtype=bool),
        metadata_json=np.asarray(json.dumps(
            sample.metadata, ensure_ascii=False, default=_json_default, sort_keys=True)),
        **image_arrays,
    )
    return output


def load_omnivla_sample_npz(path: str | Path) -> tuple[OmniVlaSample, dict[str, bytes]]:
    """Load and validate an ``.npz`` sample without requiring h5py."""
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "schema_version", "episode_path", "instruction", "frame_index",
            "target_frame_index", "goal_pose", "actions", "camera_names",
            "camera_validity", "target_camera_validity", "metadata_json",
        }
        missing = sorted(required.difference(archive.files))
        if missing:
            raise OmnivlaContractError(f"missing .npz sample keys: {missing}")
        schema = str(archive["schema_version"].item())
        if schema != OMNIVLA_SAMPLE_SCHEMA_VERSION:
            raise OmnivlaContractError(f"unsupported OmniVLA sample schema: {schema}")
        names = tuple(str(name) for name in archive["camera_names"].tolist())
        if names != CAMERA_NAMES:
            raise OmnivlaContractError(f"unexpected camera order: {names}")
        validity_values = np.asarray(archive["camera_validity"], dtype=bool)
        target_validity_values = np.asarray(archive["target_camera_validity"], dtype=bool)
        if validity_values.shape != (len(CAMERA_NAMES),):
            raise OmnivlaContractError("camera_validity must have one value per camera")
        if target_validity_values.shape != (len(CAMERA_NAMES),):
            raise OmnivlaContractError("target_camera_validity must have one value per camera")
        camera_validity = {camera: bool(validity_values[i]) for i, camera in enumerate(CAMERA_NAMES)}
        target_camera_validity = {
            camera: bool(target_validity_values[i]) for i, camera in enumerate(CAMERA_NAMES)
        }
        images: dict[str, bytes] = {}
        for side, validity in (("current", camera_validity), ("target", target_camera_validity)):
            for camera in CAMERA_NAMES:
                key = f"{side}_{camera}_jpeg"
                if key not in archive.files:
                    raise OmnivlaContractError(f"missing .npz image key: {key}")
                raw = np.asarray(archive[key])
                if raw.ndim != 1 or raw.dtype != np.uint8:
                    raise OmnivlaContractError(f"{key} must be a 1D uint8 array")
                image_bytes = raw.tobytes()
                if validity[camera] and not image_bytes:
                    raise OmnivlaContractError(f"{key} is marked valid but has no bytes")
                if not validity[camera] and image_bytes:
                    raise OmnivlaContractError(f"{key} is marked invalid but contains bytes")
                if validity[camera]:
                    images[f"{side}_{camera}"] = image_bytes
        metadata = json.loads(str(archive["metadata_json"].item()))
        sample = OmniVlaSample(
            episode_path=str(archive["episode_path"].item()),
            frame_index=int(archive["frame_index"].item()),
            target_frame_index=int(archive["target_frame_index"].item()),
            instruction=str(archive["instruction"].item()),
            goal_pose=np.asarray(archive["goal_pose"], dtype=np.float32),
            actions=np.asarray(archive["actions"], dtype=np.float32),
            camera_validity=camera_validity,
            target_camera_validity=target_camera_validity,
            metadata=metadata,
        )
        validate_omnivla_sample(sample)
        return sample, images
