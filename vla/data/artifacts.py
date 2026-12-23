"""Identity and compatibility rules shared across extraction, training and inference."""

import hashlib
import importlib.metadata
import json
import re
import warnings
from pathlib import Path

import numpy as np

ARTIFACT_VERSION = 1
LOCAL_FILES = {".json", ".safetensors", ".bin", ".model", ".tiktoken", ".txt"}


def file_sha256(path):
    with Path(path).open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def manifest_sha256(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def model_identity(model, revision):
    path = Path(model)
    if path.is_dir():
        files = {file.name: file_sha256(file) for file in sorted(path.iterdir())
                 if file.is_file() and file.suffix in LOCAL_FILES}
        if "config.json" not in files or not any(name.endswith((".safetensors", ".bin")) for name in files):
            raise ValueError(f"不完整的本地主干目录 {path}")
        return manifest_sha256(files)
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("远程主干必须指定完整的提交 SHA")
    return manifest_sha256({"model": model, "revision": revision})


def encoder_metadata(*, model, revision, max_edge, pooling, pool_grid, attn, feature_dim):
    model = str(model)
    pool_grid = int(pool_grid) if pooling == "spatial" else 0
    return {"model": model, "revision": revision or "", "max_edge": int(max_edge),
            "pooling": pooling, "pool_grid": pool_grid, "attn": attn,
            "transformers": importlib.metadata.version("transformers"),
            "model_sha256": model_identity(model, revision),
            "feature_dim": int(feature_dim), "num_tokens": pool_grid ** 2 + 1}


def state_sha256(state):
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def verify_fields(actual, expected, source, legacy=False):
    missing = []
    for key, value in expected.items():
        if key not in actual:
            missing.append(key)
        elif actual[key] != value:
            raise ValueError(f"{source}: {key} 冲突，实际 {actual[key]!r}，预期 {value!r}")
    if missing:
        message = f"{source}: 缺少元数据 {', '.join(missing)}"
        if not legacy:
            raise ValueError(message + "。历史产物可使用 --legacy-artifacts")
        warnings.warn(message, stacklevel=2)


def cache_metadata(source, source_path, encoder):
    return dict(encoder, artifact_version=ARTIFACT_VERSION, episode_sha256=file_sha256(source_path),
                instruction=str(source.attrs.get("instruction", "")),
                dataset_snapshot=str(source.attrs.get("dataset_snapshot", "")),
                task_protocol=str(source.attrs.get("task_protocol", "legacy")))


def feature_sha256(feature):
    digest = hashlib.sha256()
    digest.update(json.dumps([list(feature.shape), str(feature.dtype)]).encode())
    for start in range(0, feature.shape[0], 128):
        digest.update(np.asarray(feature[start:start + 128]).tobytes())
    return digest.hexdigest()


def verify_cache(cache, episode, expected, label, legacy=False):
    if "feat" not in cache:
        raise ValueError(f"{label}: 缺少 feat")
    feature = cache["feat"]
    shape = feature.shape
    if len(shape) not in (2, 3) or not all(shape) or shape[0] != len(episode["t"]):
        raise ValueError(f"{label}: 缓存帧数或形状与 episode 不符")
    tokens = 1 if len(shape) == 2 else int(shape[1])
    dimensions = {"feature_dim": int(shape[-1]), "num_tokens": tokens}
    verify_fields(dimensions, {key: expected[key] for key in dimensions if key in expected}, label)
    verify_fields(cache.attrs, dict(expected, **dimensions), label, legacy)
    if not legacy or "feature_sha256" in cache.attrs:
        verify_fields(cache.attrs, {"feature_sha256": feature_sha256(feature)}, label)
    checks = {"t": episode["t"][:], "frame_idx": np.arange(shape[0])}
    for key, expected_values in checks.items():
        if key in cache and not np.array_equal(cache[key][:], expected_values):
            raise ValueError(f"{label}: {key} 与 episode 帧序不符")
        if key not in cache and not legacy:
            raise ValueError(f"{label}: 缺少 {key}")
    return int(shape[-1]), tokens


def verify_checkpoint(checkpoint, legacy):
    config = checkpoint["config"]
    provenance = checkpoint.get("provenance")
    if provenance is None:
        if not legacy:
            raise ValueError("历史 checkpoint 缺少产物清单。复现时请显式指定 --legacy-artifacts")
        warnings.warn("历史 checkpoint 缺少产物清单，保留历史复现口径", stacklevel=2)
        return
    manifest = provenance["manifest"]
    if manifest.get("legacy_artifacts"):
        if not legacy:
            raise ValueError("checkpoint 含未证实来源的历史缓存，请显式指定 --legacy-artifacts")
        warnings.warn("checkpoint 含历史未核验缓存", stacklevel=2)
    verify_fields(provenance, {"manifest_sha256": manifest_sha256(manifest),
                              "state_sha256": state_sha256(checkpoint["state_dict"])}, "checkpoint")
    verify_fields(manifest, {"artifact_version": ARTIFACT_VERSION, "backbone": config["backbone"],
                             "arch": config["arch"], "num_tokens": config["num_tokens"],
                             "num_waypoints": config["num_waypoints"], "use_goal": config["use_goal"],
                             "lidar_dim": config["lidar_dim"],
                             "label_protocols": config["label_protocols"]}, "checkpoint 清单")
