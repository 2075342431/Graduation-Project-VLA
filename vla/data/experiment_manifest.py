"""从显式实验清单验证场景划分及 episode 归属。"""

import json
from collections import Counter
from pathlib import Path

import h5py


SCENE_COUNTS = {
    "train": 30, "validation": 6, "test_id": 6, "test_ood_layout": 6,
    "test_ood_light": 6, "test_ood_crop": 6,
}


def load_experiment_split(manifest_path, discovered):
    manifest_path = Path(manifest_path).resolve()
    record = json.loads(manifest_path.read_text(encoding="utf-8"))
    if record.get("schema_version") != 1:
        raise ValueError(f"{manifest_path}: 不支持的清单版本")
    root = manifest_path.parent
    layouts, scene_ids, assignments = {}, set(), {}
    scenes = {name: [] for name in SCENE_COUNTS}
    for item in record["scenes"]:
        split = item["split"]
        if split not in scenes:
            raise ValueError(f"未知实验划分 {split}")
        path = root / item["metadata"]
        metadata = json.loads(path.read_text(encoding="utf-8"))
        scene_id, layout_id = metadata["scene_id"], metadata["base_layout_id"]
        if scene_id in scene_ids or not scene_id or not layout_id:
            raise ValueError(f"{path}: 场景 ID 重复或基础布局缺失")
        scene_ids.add(scene_id)
        group = "test" if split.startswith("test_") else split
        if layouts.setdefault(layout_id, group) != group:
            raise ValueError(f"{layout_id}: 基础布局在 {layouts[layout_id]} 和 {group} 中重复")
        scenes[split].append(metadata)
        tasks = {t["name"] for t in metadata.get("navigation", {}).get("tasks", [])}
        for relative in item["episodes"]:
            episode = (root / relative).resolve()
            if episode in assignments:
                raise ValueError(f"{episode}: episode 在清单中重复")
            with h5py.File(episode, "r") as handle:
                expected = {"scene_id": scene_id, "base_layout_id": layout_id}
                if any(str(handle.attrs.get(key, "")) != value for key, value in expected.items()):
                    raise ValueError(f"{episode}: 场景或基础布局归属与清单不一致")
                if str(handle.attrs.get("task_name", "")) not in tasks:
                    raise ValueError(f"{episode}: 任务不在 {path} 中")
            assignments[episode] = split
    if record.get("protocol") == "agrigen-v0.1":
        counts = Counter({key: len(value) for key, value in scenes.items()})
        if counts != SCENE_COUNTS:
            raise ValueError(f"AgriGen V0.1 实验场景数量不一致: {dict(counts)}")
    elif "protocol" in record:
        raise ValueError(f"未知实验协议 {record['protocol']}")

    baselines = {scene["base_layout_id"]: scene for scene in scenes["test_id"]}
    for scene in scenes["test_ood_light"]:
        reference = baselines.get(scene["base_layout_id"])
        shared = ("terrain", "crop_rows", "plant_instances", "obstacles", "navigation")
        if (reference is None or scene["lighting_id"] == reference["lighting_id"]
                or any(scene.get(key) != reference.get(key) for key in shared)):
            raise ValueError(f"{scene['scene_id']}: 光照场景需与 Test-ID 配对，仅更改光照")
    seen_species = {p["crop_type"] for split in ("train", "validation") for scene in scenes[split]
                    for p in scene["plant_instances"]}
    for scene in scenes["test_ood_crop"]:
        species = {plant["crop_type"] for plant in scene["plant_instances"]}
        if not species or species & seen_species:
            raise ValueError(f"{scene['scene_id']}: 作物 OOD 包含已见物种或缺少实际植株")

    found = {Path(path).resolve(): path for path in discovered}
    unassigned = found.keys() - assignments.keys()
    if unassigned:
        raise ValueError(f"缺少清单归属的 episode: {min(unassigned)}")
    required = {p for p, split in assignments.items() if split in ("train", "validation")}
    if required - found.keys():
        raise ValueError(f"训练或验证 episode 不在 --data 下: {min(required - found.keys())}")
    result = tuple([found[p] for p in sorted(required) if assignments[p] == split]
                   for split in ("train", "validation"))
    if not all(result):
        raise ValueError("显式清单需要独立且非空的训练集和验证集")
    return result


def load_orchard_split(path, discovered):
    """Use the split frozen in a refined-orchard dataset export."""
    import hashlib
    from vla.data.orchard_baseline import json_bytes
    from vla.task_protocol import REFINED_V2

    record = json.loads(Path(path).read_text())
    snapshot = record.pop("snapshot_id")
    if (record["protocol"]["name"] != REFINED_V2
            or hashlib.sha256(json_bytes(record)).hexdigest() != snapshot):
        raise ValueError(f"{path}: 果园 V2 快照清单无效")
    expected = {row["sha256"]: row for row in record["episodes"]}
    splits = {"train": [], "val": []}
    seen = set()
    for episode in discovered:
        with h5py.File(episode, "r") as handle:
            a = handle.attrs
            source = str(a.get("source_episode_sha256", ""))
            row = expected.get(source)
            if (row is None or source in seen or a.get("dataset_snapshot") != snapshot
                    or a.get("task_protocol") != REFINED_V2
                    or (a.get("split"), a.get("instruction"), a.get("baseline_slot"), a.get("baseline_task"))
                    != (row["split"], row["instruction"], row["slot"], row["task"])):
                raise ValueError(f"{episode}: 回合身份或划分与果园快照冲突")
            seen.add(source)
            if row["split"] in splits:
                splits[row["split"]].append(episode)
    needed = {key for key, row in expected.items() if row["split"] in splits}
    if needed - seen or not all(splits.values()):
        raise ValueError(f"{path}: 训练与验证必须包含快照内的完整独立划分")
    return splits["train"], splits["val"]
