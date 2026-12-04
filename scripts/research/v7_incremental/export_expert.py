"""Export verified training-only lane segments in the existing VLA episode format."""

import argparse
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np

from dataset import ROOT, read_json, write_json

sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from collect_episodes import Episode
from vla.data.episode_dataset import EpisodeDataset

INSTRUCTION = "沿当前果行向前行驶到本段终点"


def export_episode(entry, checked, scene, destination):
    raw = Path(entry["path"])
    if checked["category"] != "row" or checked["split"] != "train" or checked["obstacle_contacts"]:
        raise ValueError(f"专家样本没有通过训练集与通行检查 {raw}")
    x, y, yaw = checked["spawn"]
    end = (x + math.cos(yaw) * checked["distance_m"], y + math.sin(yaw) * checked["distance_m"])
    task = {
        "name": "v7_incremental_" + checked["id"], "instruction": INSTRUCTION, "instruction_zh": INSTRUCTION,
        "task_type": "follow_lane_segment", "task_protocol": "v7_a_incremental_lane_segment_v1",
        "scene": "orchard", "scene_id": scene["scene_id"], "base_layout_id": scene["base_layout_id"],
        "lighting_id": scene["lighting_id"], "lane_id": checked["label"], "split": "train",
        "spawn": checked["spawn"], "centerline": [[x, y], list(end)], "target_speed": checked["speed_mps"],
        "agri_score": {"action_source": entry["source"], "raw_episode_sha256": checked["sha256"], **entry["verified"]},
    }
    converted = Episode(task, destination, fps=2.0)
    converted.goal = end
    with h5py.File(raw) as archive:
        converted.t = archive["time_s"][:].tolist()
        converted.odom = archive["odom"][:].tolist()
        converted.cmd = archive["cmd"][:].tolist()
        converted.scan = list(archive["scan_m"][:])
        converted.rgb_jpeg = list(archive["rgb_jpeg"])
        for px, py, heading in archive["xy_yaw"][:]:
            dx, dy = end[0] - px, end[1] - py
            c, s = math.cos(heading), math.sin(heading)
            converted.goal_ego.append([c * dx + s * dy, -s * dx + c * dy, math.hypot(dx, dy)])
    path = converted.save(True, "succeeded")
    if path is None:
        raise ValueError(f"专家回合帧数不足 {raw}")
    with h5py.File(path, "r") as archived:
        if not np.isfinite(archived["cmd_at_img"][:]).all() or len(archived["rgb_jpeg"]) != len(converted.t):
            raise ValueError(f"专家动作没有与相机帧对齐 {path}")
    return {"source_path": str(raw), "episode_path": path, "frames": len(converted.t), "group": checked["group"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    spec = read_json(out / "capture_spec.json")
    scene = read_json(ROOT / spec["scene_dir"] / "metadata.json")
    accepted = {entry["id"]: entry for entry in read_json(out / "episode_manifest.json")}
    destination = out / "vla_expert_episodes"
    destination.mkdir(exist_ok=False)
    exported = [export_episode(entry, accepted[entry["episode"]], scene, destination)
                for entry in read_json(out / "expert_action_manifest.json")]
    dataset = EpisodeDataset([entry["episode_path"] for entry in exported], {INSTRUCTION: 0}, train=False, augment=False)
    first = dataset[0]
    if len(dataset.episodes) != len(exported) or not first:
        raise ValueError("现有 VLA 数据入口无法完整读取专家回合")
    write_json(out / "vla_expert_export.json", {
        "task_protocol": "v7_a_incremental_lane_segment_v1", "split": "train",
        "episodes": exported, "samples_readable_by_episode_dataset": len(dataset),
    })
    print(json.dumps({"episodes": len(exported), "loader_samples": len(dataset)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
