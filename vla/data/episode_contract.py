"""V4 episode 与特征缓存的统一数据契约。

采集器、训练数据集和特征提取脚本共用这里的字段语义、校验和坐标/标签
转换，避免同一份 HDF5 在不同入口出现不同解释。旧 episode 没有
``schema_version`` 时按兼容模式读取；缺失的新元数据只会产生 warning，
而核心数组结构和类型仍然会被检查。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np


EPISODE_SCHEMA_VERSION = "v4.episode.v1"
FEATURE_CACHE_SCHEMA_VERSION = "v4.feature_cache.v1"

# These fields are required for newly written episodes. Legacy files without a
# schema_version are accepted with defaults and warnings for metadata fields.
REQUIRED_ATTRS = (
    "instruction",
    "instruction_zh",
    "task_name",
    "task_type",
    "target",
    "scene",
    "scene_family",
    "layout_id",
    "layout_json",
    "layout_seed",
    "lighting_id",
    "split",
    "trajectory_id",
    "instruction_template_id",
    "success",
    "status",
    "fps",
    "sim_start",
    "sim_end",
    "duration_sim",
)

REQUIRED_DATASETS = (
    "t",
    "rgb_jpeg",
    "goal_ego",
    "odom_at_img",
    "cmd_at_img",
    "odom",
    "cmd",
)

CAMERA_NAMES = ("front", "left", "right", "rear")
OPTIONAL_CAMERA_DATASETS = {
    "left": ("camera_left_jpeg", "camera_left_valid"),
    "right": ("camera_right_jpeg", "camera_right_valid"),
    "rear": ("camera_rear_jpeg", "camera_rear_valid"),
}

# Stop label thresholds are part of the training contract, not an implementation
# detail duplicated in a dataset loader.
STOP_DISTANCE_M = 0.35
STOP_END_WINDOW_S = 2.0
STOP_END_DISTANCE_M = 0.5


class EpisodeContractError(ValueError):
    """Raised when an episode or feature cache violates the contract."""


@dataclass(frozen=True)
class EpisodeValidation:
    path: str
    schema_version: str
    legacy: bool
    frames: int
    attrs: dict[str, Any]
    camera_validity: dict[str, np.ndarray]
    warnings: tuple[str, ...] = ()


@dataclass
class EpisodeData:
    path: str
    attrs: dict[str, Any]
    t: np.ndarray
    goal_ego: np.ndarray
    odom_at_img: np.ndarray
    cmd_at_img: np.ndarray
    odom: np.ndarray
    cmd: np.ndarray
    validation: EpisodeValidation
    scan: np.ndarray | None = None
    rgb_jpeg: list[bytes] | None = None
    depth_png: list[bytes] | None = None
    depth_valid: np.ndarray | None = None
    cmd_valid: np.ndarray | None = None
    odom_valid: np.ndarray | None = None
    camera_validity: dict[str, np.ndarray] = field(default_factory=dict)
    camera_jpegs: dict[str, list[bytes]] = field(default_factory=dict)


@dataclass(frozen=True)
class FeatureCacheValidation:
    source_path: str
    cache_path: str
    frames: int
    feature_dim: int
    source_identity: str
    warnings: tuple[str, ...] = ()


@contextmanager
def _open_h5(source) -> Iterator[h5py.File]:
    if isinstance(source, (str, Path)):
        with h5py.File(source, "r") as f:
            yield f
    else:
        yield source


def apply_episode_schema(f: h5py.File, camera_names=CAMERA_NAMES) -> None:
    """Write V4 schema metadata onto a newly created HDF5 episode."""
    f.attrs["schema_version"] = EPISODE_SCHEMA_VERSION
    f.attrs["time_unit"] = "s"
    f.attrs["pose_frame"] = "odom"
    f.attrs["goal_frame"] = "base_link"
    f.attrs["action_frame"] = "base_link"
    f.attrs["goal_ego_columns"] = "dx,dy,dist"
    f.attrs["cmd_at_img_columns"] = "v,w"
    f.attrs["odom_at_img_columns"] = "x,y,yaw,v"
    f.attrs["camera_names"] = ",".join(camera_names)
    f.attrs["camera_validity_dtype"] = "uint8"


def _require_dataset(f: h5py.File, name: str, *, ndim: int,
                     allow_empty: bool = False) -> np.ndarray:
    if name not in f:
        raise EpisodeContractError(f"missing required dataset: {name}")
    dset = f[name]
    if len(dset.shape) != ndim:
        raise EpisodeContractError(
            f"dataset {name} must be {ndim}D, got shape {dset.shape}")
    if not allow_empty and dset.shape[0] == 0:
        raise EpisodeContractError(f"dataset {name} must not be empty")
    return np.asarray(dset)


def _require_finite(name: str, array: np.ndarray) -> None:
    if not np.all(np.isfinite(array)):
        raise EpisodeContractError(f"dataset {name} contains non-finite values")


def _check_time_axis(name: str, times: np.ndarray) -> None:
    if times.ndim != 1:
        raise EpisodeContractError(f"dataset {name} must be 1D")
    if not np.all(np.isfinite(times)):
        raise EpisodeContractError(f"dataset {name} contains non-finite timestamps")
    if len(times) > 1 and np.any(np.diff(times) < -1e-9):
        raise EpisodeContractError(f"dataset {name} timestamps must be non-decreasing")


def _check_binary_mask(name: str, mask: np.ndarray, frames: int) -> None:
    if mask.shape != (frames,):
        raise EpisodeContractError(
            f"dataset {name} must have shape ({frames},), got {mask.shape}")
    if np.asarray(mask).dtype.kind not in "biu":
        raise EpisodeContractError(f"dataset {name} must be a boolean/integer mask")
    if not np.all((mask == 0) | (mask == 1)):
        raise EpisodeContractError(f"dataset {name} values must be 0 or 1")


def _camera_validity(f: h5py.File, frames: int, legacy: bool,
                     warnings: list[str]) -> dict[str, np.ndarray]:
    validity: dict[str, np.ndarray] = {}
    if "camera_valid" in f:
        front = np.asarray(f["camera_valid"], dtype=bool)
        _check_binary_mask("camera_valid", front, frames)
    else:
        if not legacy:
            raise EpisodeContractError("missing required dataset: camera_valid")
        # Legacy episodes implicitly treat every stored front JPEG as valid.
        front = np.ones(frames, dtype=bool)
        warnings.append("camera_valid missing; assuming all rgb_jpeg frames are valid")
    validity["front"] = front

    for camera, (jpeg_name, valid_name) in OPTIONAL_CAMERA_DATASETS.items():
        has_jpeg = jpeg_name in f
        has_valid = valid_name in f
        if has_jpeg != has_valid:
            raise EpisodeContractError(
                f"camera {camera} must provide both {jpeg_name} and {valid_name}")
        if has_jpeg:
            jpeg = f[jpeg_name]
            if len(jpeg.shape) != 1 or jpeg.shape[0] != frames:
                raise EpisodeContractError(
                    f"dataset {jpeg_name} must have shape ({frames},), got {jpeg.shape}")
            mask = np.asarray(f[valid_name], dtype=bool)
            _check_binary_mask(valid_name, mask, frames)
            validity[camera] = mask
        else:
            validity[camera] = np.zeros(frames, dtype=bool)
    return validity


def _validate_h5(f: h5py.File, path: str = "<memory>") -> tuple[EpisodeValidation, dict[str, Any]]:
    warnings: list[str] = []
    schema_value = f.attrs.get("schema_version", "")
    if isinstance(schema_value, bytes):
        schema_value = schema_value.decode("utf-8", errors="replace")
    schema_version = str(schema_value or "")
    legacy = not bool(schema_version)
    if not legacy and schema_version != EPISODE_SCHEMA_VERSION:
        raise EpisodeContractError(
            f"unsupported episode schema_version: {schema_version}")

    if legacy:
        warnings.append("legacy episode without schema_version; using compatibility mode")

    attrs: dict[str, Any] = {}
    for key in REQUIRED_ATTRS:
        if key not in f.attrs:
            if legacy:
                if key != "fps":
                    warnings.append(f"legacy episode missing attr {key}")
            else:
                raise EpisodeContractError(f"missing required attr: {key}")
        else:
            value = f.attrs[key]
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            if isinstance(value, np.generic):
                value = value.item()
            attrs[key] = value

    for name in REQUIRED_DATASETS:
        if name not in f:
            raise EpisodeContractError(f"missing required dataset: {name}")

    t_ds = f["t"]
    if len(t_ds.shape) != 1 or t_ds.shape[0] == 0:
        raise EpisodeContractError(
            f"dataset t must be non-empty 1D, got shape {t_ds.shape}")
    t = np.asarray(t_ds, dtype=np.float64)
    frames = len(t)
    _check_time_axis("t", t)

    rgb = f["rgb_jpeg"]
    if len(rgb.shape) != 1 or rgb.shape[0] != frames:
        raise EpisodeContractError(
            f"dataset rgb_jpeg must have shape ({frames},), got {rgb.shape}")

    goal_ego = _require_dataset(f, "goal_ego", ndim=2)
    if goal_ego.shape != (frames, 3):
        raise EpisodeContractError(
            f"dataset goal_ego must have shape ({frames}, 3), got {goal_ego.shape}")
    _require_finite("goal_ego", np.asarray(goal_ego, dtype=np.float64))
    if np.any(np.asarray(goal_ego)[:, 2] < 0):
        raise EpisodeContractError("goal_ego distance column must be non-negative")

    odom_at_img = _require_dataset(f, "odom_at_img", ndim=2)
    if odom_at_img.shape != (frames, 4):
        raise EpisodeContractError(
            f"dataset odom_at_img must have shape ({frames}, 4), got {odom_at_img.shape}")
    _require_finite("odom_at_img", np.asarray(odom_at_img, dtype=np.float64))

    cmd_at_img = _require_dataset(f, "cmd_at_img", ndim=2)
    if cmd_at_img.shape != (frames, 2):
        raise EpisodeContractError(
            f"dataset cmd_at_img must have shape ({frames}, 2), got {cmd_at_img.shape}")
    _require_finite("cmd_at_img", np.asarray(cmd_at_img, dtype=np.float64))

    odom = _require_dataset(f, "odom", ndim=2, allow_empty=False)
    if odom.shape[1] != 6:
        raise EpisodeContractError(f"dataset odom must have 6 columns, got {odom.shape}")
    _require_finite("odom", np.asarray(odom, dtype=np.float64))
    _check_time_axis("odom[:,0]", np.asarray(odom, dtype=np.float64)[:, 0])

    cmd = _require_dataset(f, "cmd", ndim=2, allow_empty=True)
    if cmd.shape[1] != 3:
        raise EpisodeContractError(f"dataset cmd must have 3 columns, got {cmd.shape}")
    if cmd.shape[0]:
        _require_finite("cmd", np.asarray(cmd, dtype=np.float64))
        _check_time_axis("cmd[:,0]", np.asarray(cmd, dtype=np.float64)[:, 0])

    if "scan" in f:
        scan = f["scan"]
        if len(scan.shape) != 2 or scan.shape[0] != frames or scan.shape[1] == 0:
            raise EpisodeContractError(
                f"dataset scan must have shape ({frames}, N) with N>0, got {scan.shape}")

    if ("depth_png" in f) != ("depth_valid" in f):
        raise EpisodeContractError("depth_png and depth_valid must be present together")
    if "depth_png" in f:
        depth = f["depth_png"]
        if len(depth.shape) != 1 or depth.shape[0] != frames:
            raise EpisodeContractError(
                f"dataset depth_png must have shape ({frames},), got {depth.shape}")
        _check_binary_mask("depth_valid", np.asarray(f["depth_valid"], dtype=bool), frames)

    for optional_mask in ("cmd_valid", "odom_valid"):
        if optional_mask in f:
            _check_binary_mask(optional_mask, np.asarray(f[optional_mask], dtype=bool), frames)

    camera_validity = _camera_validity(f, frames, legacy, warnings)

    for key in ("camera_fx", "camera_fy", "camera_cx", "camera_cy",
                "camera_width", "camera_height"):
        if key in f.attrs:
            attrs[key] = f.attrs[key]
    camera_keys = ("camera_fx", "camera_fy", "camera_cx", "camera_cy",
                   "camera_width", "camera_height")
    present_camera_keys = [key for key in camera_keys if key in attrs]
    if present_camera_keys and len(present_camera_keys) != len(camera_keys):
        missing = [key for key in camera_keys if key not in attrs]
        raise EpisodeContractError(f"incomplete camera intrinsics; missing {missing}")
    if present_camera_keys:
        for key in ("camera_fx", "camera_fy", "camera_width", "camera_height"):
            if float(attrs[key]) <= 0:
                raise EpisodeContractError(f"{key} must be positive")

    if "goal_global" in f.attrs:
        goal_global = np.asarray(f.attrs["goal_global"], dtype=np.float64)
        if goal_global.shape != (2,) or not np.all(np.isfinite(goal_global)):
            raise EpisodeContractError("goal_global must be a finite (2,) attr")
        attrs["goal_global"] = goal_global

    if "migration_schema_version" in f.attrs:
        migration_schema = f.attrs["migration_schema_version"]
        if isinstance(migration_schema, bytes):
            migration_schema = migration_schema.decode("utf-8", errors="replace")
        attrs["migration_schema_version"] = str(migration_schema)
        for key in ("migration_source_path", "migration_source_identity",
                    "migration_source_schema", "migration_note"):
            if key not in f.attrs:
                raise EpisodeContractError(
                    f"migration metadata is incomplete; missing {key}")
            value = f.attrs[key]
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            attrs[key] = str(value)

    if "fps" in attrs:
        fps = float(attrs["fps"])
        if fps <= 0 or not math.isfinite(fps):
            raise EpisodeContractError(f"fps must be positive, got {attrs.get('fps')!r}")
    elif legacy:
        # Pre-schema episodes did not always store frame rate; training reads
        # the timestamp array directly, so keep the file readable with a note.
        warnings.append("legacy episode missing fps")
    else:
        raise EpisodeContractError("missing required attr: fps")
    sim_start = float(attrs.get("sim_start", t[0]))
    sim_end = float(attrs.get("sim_end", t[-1]))
    duration = float(attrs.get("duration_sim", sim_end - sim_start))
    if sim_end < sim_start - 1e-6 or duration < -1e-6:
        raise EpisodeContractError("sim_end/duration_sim cannot precede sim_start")
    if abs(duration - (sim_end - sim_start)) > max(1e-3, 1e-3 * max(abs(duration), 1.0)):
        raise EpisodeContractError("duration_sim does not match sim_end - sim_start")
    if not legacy and abs(sim_start - float(t[0])) > 1e-3:
        raise EpisodeContractError("sim_start must equal the first image timestamp")
    if not legacy and abs(sim_end - float(t[-1])) > 1e-3:
        raise EpisodeContractError("sim_end must equal the last image timestamp")

    success = int(attrs.get("success", 0))
    if success not in (0, 1):
        raise EpisodeContractError(f"success must be 0 or 1, got {success}")

    validation = EpisodeValidation(
        path=str(path),
        schema_version=schema_version or "legacy",
        legacy=legacy,
        frames=frames,
        attrs=attrs,
        camera_validity=camera_validity,
        warnings=tuple(sorted(set(warnings))),
    )
    return validation, attrs


def validate_episode(source) -> EpisodeValidation:
    """Validate an episode path or an open HDF5 file and return a summary."""
    with _open_h5(source) as f:
        validation, _ = _validate_h5(f, str(source))
        return validation


def load_episode(source, include_images: bool = False) -> EpisodeData:
    """Validate and load an episode into an object with stable field semantics."""
    with _open_h5(source) as f:
        validation, attrs = _validate_h5(f, str(source))
        data = EpisodeData(
            path=str(source),
            attrs=dict(attrs),
            t=np.asarray(f["t"], dtype=np.float64),
            goal_ego=np.asarray(f["goal_ego"], dtype=np.float32),
            odom_at_img=np.asarray(f["odom_at_img"], dtype=np.float32),
            cmd_at_img=np.asarray(f["cmd_at_img"], dtype=np.float32),
            odom=np.asarray(f["odom"], dtype=np.float64),
            cmd=np.asarray(f["cmd"], dtype=np.float64),
            validation=validation,
            scan=np.asarray(f["scan"], dtype=np.float32) if "scan" in f else None,
            depth_valid=np.asarray(f["depth_valid"], dtype=bool) if "depth_valid" in f else None,
            cmd_valid=np.asarray(f["cmd_valid"], dtype=bool) if "cmd_valid" in f else None,
            odom_valid=np.asarray(f["odom_valid"], dtype=bool) if "odom_valid" in f else None,
            camera_validity={k: v.copy() for k, v in validation.camera_validity.items()},
        )
        if include_images:
            data.rgb_jpeg = [bytes(value) for value in f["rgb_jpeg"]]
            data.camera_jpegs["front"] = list(data.rgb_jpeg)
            for camera, (jpeg_name, _) in OPTIONAL_CAMERA_DATASETS.items():
                if jpeg_name in f:
                    data.camera_jpegs[camera] = [bytes(value) for value in f[jpeg_name]]
            if "depth_png" in f:
                data.depth_png = [bytes(value) for value in f["depth_png"]]
        return data


def interpolate_pose(odom: np.ndarray, yaw_unwrapped: np.ndarray,
                     t: float) -> tuple[float, float, float, float]:
    """Interpolate ``(x, y, yaw, v)`` at time ``t`` from ``odom``.

    ``odom`` has columns ``(t, x, y, yaw, v, w)``. Boundary times clamp to the
    first/last sample, matching the historical dataset loader behavior.
    """
    ts = odom[:, 0]
    if t <= ts[0]:
        return odom[0, 1], odom[0, 2], yaw_unwrapped[0], odom[0, 4]
    if t >= ts[-1]:
        return odom[-1, 1], odom[-1, 2], yaw_unwrapped[-1], odom[-1, 4]
    j = int(np.searchsorted(ts, t))
    i = j - 1
    a = (t - ts[i]) / max(ts[j] - ts[i], 1e-9)
    x = odom[i, 1] + a * (odom[j, 1] - odom[i, 1])
    y = odom[i, 2] + a * (odom[j, 2] - odom[i, 2])
    yaw = yaw_unwrapped[i] + a * (yaw_unwrapped[j] - yaw_unwrapped[i])
    v = odom[i, 4] + a * (odom[j, 4] - odom[i, 4])
    return x, y, yaw, v


def world_to_ego(x: float, y: float, yaw: float,
                 gx: float, gy: float) -> tuple[float, float]:
    """Convert a world-frame target to the vehicle's forward-left frame."""
    dx, dy = gx - x, gy - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def goal_ego_to_world(x: float, y: float, yaw: float,
                      gx_ego: float, gy_ego: float) -> tuple[float, float]:
    """Convert a forward-left ego target back to world coordinates."""
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * gx_ego - s * gy_ego, y + s * gx_ego + c * gy_ego


def stop_label(sim_time: float, sim_end: float, dist_goal: float) -> float:
    """Canonical stop label used by all training datasets."""
    stop = 1.0 if dist_goal < STOP_DISTANCE_M else 0.0
    if sim_time + STOP_END_WINDOW_S > sim_end and dist_goal < STOP_END_DISTANCE_M:
        stop = 1.0
    return stop


def build_episode_identity(source) -> str:
    """Return a stable content identity used by feature caches.

    The digest covers metadata, timing, goal/action arrays and the encoded
    front-camera JPEG bytes. JPEG decoding is deliberately avoided, but image
    content must be included: an unchanged frame count alone cannot prove that
    a cache was computed from the same observations.
    """
    with _open_h5(source) as f:
        h = hashlib.sha256()
        for key in ("instruction", "instruction_zh", "task_name", "task_type",
                    "target", "scene", "layout_id", "trajectory_id",
                    "instruction_template_id"):
            value = f.attrs.get(key, "")
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            h.update(f"{key}={value}\0".encode("utf-8"))
        for name in ("t", "goal_ego", "odom_at_img", "cmd_at_img", "odom", "cmd"):
            array = np.ascontiguousarray(np.asarray(f[name]))
            h.update(name.encode("ascii"))
            h.update(str(array.shape).encode("ascii"))
            h.update(str(array.dtype).encode("ascii"))
            h.update(array.tobytes())
        h.update(f"rgb_jpeg_count={len(f['rgb_jpeg'])}\0".encode("ascii"))
        for index, value in enumerate(f["rgb_jpeg"]):
            raw = bytes(value)
            h.update(f"rgb_jpeg[{index}]={len(raw)}\0".encode("ascii"))
            h.update(raw)
        if "camera_valid" in f:
            mask = np.ascontiguousarray(np.asarray(f["camera_valid"], dtype=np.uint8))
            h.update(b"camera_valid")
            h.update(mask.tobytes())
        if "goal_global" in f.attrs:
            goal = np.ascontiguousarray(np.asarray(f.attrs["goal_global"], dtype=np.float64))
            h.update(b"goal_global")
            h.update(goal.tobytes())
        return h.hexdigest()


def _normalize_revision(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value)


def validate_feature_cache(source_path, cache_path,
                           expected_backbone: dict[str, Any] | None = None,
                           allow_legacy_cache: bool = False
                           ) -> FeatureCacheValidation:
    """Validate that a feature cache still matches its source episode.

    Compatibility reads can explicitly opt into ``allow_legacy_cache=True``.
    Training callers leave the default false: old caches without identity are
    rejected, because readability does not prove that their features came from
    the current episode, instruction and backbone configuration.
    """
    warnings: list[str] = []
    with h5py.File(source_path, "r") as src:
        src_validation, src_attrs = _validate_h5(src, str(source_path))
        expected_identity = build_episode_identity(src)
        n_src = src_validation.frames
        src_t = np.asarray(src["t"], dtype=np.float64)
        src_instruction = str(src_attrs.get("instruction", ""))

    with h5py.File(cache_path, "r") as cache:
        if "feat" not in cache:
            raise EpisodeContractError(f"{cache_path} has no feat dataset")
        feat = cache["feat"]
        if len(feat.shape) != 2 or feat.shape[0] == 0 or feat.shape[1] == 0:
            raise EpisodeContractError(
                f"feature dataset must have shape (T, D), got {feat.shape}")
        n_feat, dim = int(feat.shape[0]), int(feat.shape[1])
        if n_src != n_feat:
            raise EpisodeContractError(
                f"frame mismatch {source_path}: episode={n_src}, feature={n_feat}")
        if "t" in cache:
            cache_t = np.asarray(cache["t"], dtype=np.float64)
            if cache_t.shape != (n_feat,) or not np.allclose(cache_t, src_t, atol=1e-6):
                raise EpisodeContractError(f"timestamp mismatch in feature cache {cache_path}")
        else:
            if allow_legacy_cache:
                warnings.append("feature cache has no t dataset")
            else:
                raise EpisodeContractError(f"feature cache has no t dataset: {cache_path}")
        if "frame_idx" in cache:
            frame_idx = np.asarray(cache["frame_idx"])
            if frame_idx.shape != (n_feat,) or not np.array_equal(
                    frame_idx, np.arange(n_feat)):
                raise EpisodeContractError(f"frame_idx mismatch in feature cache {cache_path}")
        elif not allow_legacy_cache:
            raise EpisodeContractError(f"feature cache has no frame_idx: {cache_path}")
        if "num_frames" in cache.attrs and int(cache.attrs["num_frames"]) != n_feat:
            raise EpisodeContractError(f"num_frames mismatch in feature cache {cache_path}")
        if "instruction" in cache.attrs:
            cache_instruction = cache.attrs.get("instruction", "")
            if isinstance(cache_instruction, bytes):
                cache_instruction = cache_instruction.decode("utf-8", errors="replace")
            if str(cache_instruction) != src_instruction:
                raise EpisodeContractError(f"instruction mismatch in feature cache {cache_path}")
        elif allow_legacy_cache:
            warnings.append("legacy feature cache has no instruction attr")
        else:
            raise EpisodeContractError(f"feature cache has no instruction attr: {cache_path}")
        if "source_identity" in cache.attrs:
            cache_identity = str(cache.attrs["source_identity"])
            if cache_identity != expected_identity:
                raise EpisodeContractError(
                    f"source_identity mismatch in feature cache {cache_path}")
        elif allow_legacy_cache:
            warnings.append("feature cache has no source_identity; legacy cache accepted")
        else:
            raise EpisodeContractError(f"feature cache has no source_identity: {cache_path}")

        if expected_backbone:
            expected_dim = expected_backbone.get("feature_dim")
            if expected_dim is not None and int(expected_dim) != int(dim):
                raise EpisodeContractError(
                    f"feature dimension mismatch in {cache_path}: expected "
                    f"{expected_dim}, got {dim}")
            checks = {
                "feature_dim": expected_dim,
                "max_edge": expected_backbone.get("max_edge"),
                "pooling": expected_backbone.get("pooling"),
            }
            for key in ("model", "revision"):
                if expected_backbone.get(key) is not None and key not in cache.attrs:
                    if allow_legacy_cache:
                        warnings.append(f"feature cache has no {key}; legacy cache accepted")
                    else:
                        raise EpisodeContractError(f"feature cache has no {key}: {cache_path}")
            for key, expected in checks.items():
                if expected is None:
                    continue
                if key not in cache.attrs:
                    if allow_legacy_cache:
                        warnings.append(f"feature cache has no {key}; cannot verify {expected!r}")
                        continue
                    raise EpisodeContractError(
                        f"feature cache has no {key}; cannot verify {expected!r}")
                actual = cache.attrs[key].item() if isinstance(cache.attrs[key], np.generic) else cache.attrs[key]
                if key == "max_edge" or key == "feature_dim":
                    if key == "feature_dim":
                        same = int(actual) == int(expected) == int(dim)
                    else:
                        same = int(actual) == int(expected)
                else:
                    same = str(actual) == str(expected)
                if not same:
                    raise EpisodeContractError(
                        f"feature cache {key} mismatch: expected {expected!r}, got {actual!r}")
            for key in ("model", "revision"):
                expected = expected_backbone.get(key)
                if expected is None:
                    continue
                if key not in cache.attrs:
                    continue
                actual = cache.attrs[key]
                if isinstance(actual, bytes):
                    actual = actual.decode("utf-8", errors="replace")
                if _normalize_revision(actual) != _normalize_revision(expected):
                    raise EpisodeContractError(
                        f"feature cache {key} mismatch: expected {expected!r}, got {actual!r}")

    return FeatureCacheValidation(
        source_path=str(source_path),
        cache_path=str(cache_path),
        frames=int(n_feat),
        feature_dim=int(dim),
        source_identity=expected_identity,
        warnings=tuple(warnings),
    )
