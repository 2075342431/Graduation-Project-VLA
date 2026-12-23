"""Review views and build the frozen image/episode index for incremental matching."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "configs/tasks/research/v7_a_incremental_memory_v1.json"
SPLITS = ("train", "calibration", "test")
REVIEW_FRACTIONS = (0.18, 0.50, 0.82)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def candidates(count, fractions):
    return sorted({round((count - 1) * fraction) for fraction in fractions})


def load_episode(out, spec, clip):
    path = out / "episodes" / f'{clip["id"]}.h5'
    if not path.is_file():
        return None
    with h5py.File(path) as archive:
        record = json.loads(archive.attrs["record_json"])
        if archive.attrs["scene_id"] != spec["scene_id"] or any(record[key] != value for key, value in clip.items()):
            raise ValueError(f"回合与冻结配置不一致 {path}")
        if record["status"] != "succeeded" or record["obstacle_contacts"]:
            raise ValueError(f"回合未通过通行验收 {path}")
        if record["frames"] != len(archive["rgb_jpeg"]):
            raise ValueError(f"回合帧数不一致 {path}")
    return path, record


def review(out, spec):
    render = out / "review"
    render.mkdir(exist_ok=True)
    proposed = {}
    for split in SPLITS:
        files = []
        for clip in spec["clips"]:
            if clip["split"] == split and clip["category"] != "row":
                entry = load_episode(out, spec, clip)
                if entry is not None:
                    files.append((clip, *entry))
        if not files:
            continue
        sheet = Image.new("RGB", (1060, 205 * len(files)), "#1d292b")
        draw = ImageDraw.Draw(sheet)
        for row, (clip, path, record) in enumerate(files):
            indexes = candidates(record["frames"], REVIEW_FRACTIONS)
            proposed[clip["id"]] = indexes
            with h5py.File(path) as episode:
                for col, index in enumerate(indexes):
                    tile = Image.open(BytesIO(episode["rgb_jpeg"][index].tobytes())).convert("RGB")
                    tile.thumbnail((342, 180))
                    x, y = 350 * col + 4, 205 * row + 4
                    sheet.paste(tile, (x, y))
                    draw.text((x, y + 180), f'{clip["id"]}  frame {index}', fill="white")
        sheet.save(render / f"{split}.jpg", quality=89)
    write_json(render / "proposed_frames.json", proposed)


def source_stamp(item):
    return {
        "time_s": item[0], "xy_yaw": item[1].tolist(),
        "image_sha256": sha256(item[2]).hexdigest(),
    }


def package(out, spec, annotations_path):
    review_marks = read_json(annotations_path)
    coverage = Counter()
    total_frames = total_lidar_points = 0
    max_scan_gap = max_cloud_gap = 0.0
    records, images, poses, origins, expert_clips = [], [], [], [], []
    all_episode_poses = {split: [] for split in SPLITS}
    episode_manifest = []
    clips = spec["clips"]
    group_splits = {}
    for clip in clips:
        prior_split = group_splits.setdefault(clip["group"], clip["split"])
        if prior_split != clip["split"]:
            raise ValueError(f'同一采集组跨划分 {clip["group"]}')
        entry = load_episode(out, spec, clip)
        if entry is None:
            raise FileNotFoundError(f'缺少冻结配置里的回合 {clip["id"]}')
        path, record = entry
        with path.open("rb") as contents:
            digest = file_digest(contents, "sha256").hexdigest()
        episode_manifest.append({**record, "archive": str(path.resolve()), "sha256": digest})
        coverage[clip["split"], clip["category"]] += 1
        with h5py.File(path) as episode:
            stamps = episode["time_s"][:]
            odo = episode["xy_yaw"][:]
            times_scan = episode["scan_time_s"][:]
            times_cloud = episode["lidar_3d/time_s"][:]
            offsets = episode["lidar_3d/offsets"][:]
            if (len(stamps) < 3 or np.any(np.diff(stamps) <= 0)
                    or len(odo) != len(stamps) or len(offsets) != len(stamps) + 1
                    or np.any(np.diff(offsets) <= 0) or offsets[-1] != len(episode["lidar_3d/points_xyz_ring"])
                    or np.max(np.abs(times_scan - stamps)) > 0.13
                    or np.max(np.abs(times_cloud - stamps)) > 0.20):
                raise ValueError(f'观测数据未通过同步或点云完整性校验 {clip["id"]}')
            total_frames += len(stamps)
            total_lidar_points += int(offsets[-1])
            max_scan_gap = max(max_scan_gap, float(np.abs(times_scan - stamps).max()))
            max_cloud_gap = max(max_cloud_gap, float(np.abs(times_cloud - stamps).max()))
            all_episode_poses[clip["split"]].append(odo)
            if clip["category"] == "row":
                count = (0.20, 0.35, 0.50, 0.65, 0.80) if clip["split"] == "train" else (0.25, 0.50, 0.75)
                indexes = candidates(len(stamps), count)
                note = "果行位置和朝向由回合与真值标注"
                if len(episode["cmd"]) < 8 or record["max_cross_track_m"] >= 0.36:
                    raise ValueError(f'专家轨迹未通过采集控制验收 {clip["id"]}')
                if clip["split"] == "train":
                    expert_clips.append({
                        "episode": clip["id"], "path": str(path.resolve()), "split": clip["split"],
                        "source": "scripted_pose_feedback",
                        "task": "沿当前果行行驶指定短段",
                        "verified": {"no_obstacle_contact": True, "max_cross_track_m": record["max_cross_track_m"],
                                     "distance_m": record["advance_m"], "camera_frames": len(stamps)},
                        "datasets": {"action": "cmd", "odometry": "odom", "rgb": "rgb_jpeg"},
                    })
            else:
                reviewed = review_marks[clip["id"]]
                indexes, note = reviewed["frames"], reviewed["note"]
                if not set(indexes) <= set(candidates(len(stamps), REVIEW_FRACTIONS)):
                    raise ValueError(f'选择了未列入核对画面的帧 {clip["id"]}')
                if not indexes:
                    raise ValueError(f'没有合格观察帧，需要补采 {clip["id"]}')
            for index in indexes:
                rgb = episode["rgb_jpeg"][index].tobytes()
                info = source_stamp((float(stamps[index]), odo[index], rgb))
                records.append({
                    "frame": len(images), "episode": clip["id"], "split": clip["split"],
                    "group": clip["group"], "category": clip["category"], "label": clip["label"], "view": clip["view"],
                    "source_archive": str(path.resolve()), "source_frame": index, "review": note, **info,
                })
                images.append(rgb)
                poses.append(odo[index])
                origins.append(clip["split"])

    expected_review = {clip["id"] for clip in clips if clip["category"] != "row"}
    if set(review_marks) != expected_review:
        raise ValueError("目视核对表与三类采集回合不一致")
    older = ROOT / spec["frozen_retrieval"] / "holdout.h5"
    with h5py.File(older) as heldout:
        old_hashes = {sha256(image.tobytes()).hexdigest() for image in heldout["rgb_jpeg"]}
        old_poses = heldout["xy_yaw"][:]
    with h5py.File(ROOT / spec["source_survey"]) as source:
        prior_hashes = {sha256(image.tobytes()).hexdigest() for image in source["rgb_jpeg"]}

    poses_by_split = {split: np.concatenate(parts) for split, parts in all_episode_poses.items()}
    protected = np.concatenate((poses_by_split["calibration"], poses_by_split["test"], old_poses))
    separated = Counter()
    index_sets = {split: {r["image_sha256"] for r in records if r["split"] == split} for split in SPLITS}
    if index_sets["calibration"] & index_sets["test"] or (index_sets["calibration"] | index_sets["test"]) & (old_hashes | prior_hashes):
        raise ValueError("校准或留出测试与既有回合存在完全重复图像")
    held_out_poses = np.concatenate((poses_by_split["test"], old_poses))

    def overlaps(pose, others):
        distance = np.linalg.norm(others[:, :2] - pose[:2], axis=1)
        delta = (others[:, 2] - pose[2] + np.pi) % (2 * np.pi) - np.pi
        return bool(np.any((distance <= spec["near_duplicate_m"])
                           & (np.abs(delta) <= np.deg2rad(spec["near_duplicate_deg"]))))

    calibration_filtered = Counter()
    held_image_hashes = index_sets["calibration"] | index_sets["test"] | old_hashes | prior_hashes
    for record, pose in zip(records, poses):
        if record["split"] == "calibration":
            record["calibration_eligible"] = not overlaps(pose, held_out_poses)
            if not record["calibration_eligible"]:
                calibration_filtered[record["category"]] += 1
        elif record["split"] == "train":
            duplicate = record["image_sha256"] in held_image_hashes
            record["train_eligible"] = not (overlaps(pose, protected) or duplicate)
            if not record["train_eligible"]:
                separated[record["category"]] += 1

    target = out / "incremental_images.h5"
    with h5py.File(target, "x") as archive:
        archive.attrs["scene_id"] = spec["scene_id"]
        archive.create_dataset("xy_yaw", data=poses)
        archive.create_dataset("time_s", data=[r["time_s"] for r in records])
        dataset = archive.create_dataset("rgb_jpeg", (len(images),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
        for i, blob in enumerate(images):
            dataset[i] = np.frombuffer(blob, dtype=np.uint8)
    write_json(out / "frame_index.json", records)
    write_json(out / "episode_manifest.json", episode_manifest)
    write_json(out / "capture_spec.json", spec)
    write_json(out / "expert_action_manifest.json", expert_clips)
    result = {
        "episodes": len(clips), "by_split": {
            split: {category: coverage[split, category] for category in ("row", "landmark", "negative")}
            for split in SPLITS
        },
        "captured_rgb_frames": total_frames, "captured_lidar_points": total_lidar_points,
        "max_image_scan_delta_s": max_scan_gap, "max_image_cloud_delta_s": max_cloud_gap,
        "candidate_frames": len(records), "training_overlap_filtered": dict(separated),
        "training_eligible_frames": sum(r.get("train_eligible", False) for r in records),
        "calibration_overlap_filtered": dict(calibration_filtered),
        "calibration_eligible_frames": sum(r.get("calibration_eligible", False) for r in records),
        "expert_action_episodes": len(expert_clips),
        "scene_id": spec["scene_id"],
        "recorded_episode_distance_m": sum(record["advance_m"] for record in episode_manifest),
        "max_cross_track_m": max(record["max_cross_track_m"] for record in episode_manifest),
        "obstacle_contacts": sum(record["obstacle_contacts"] for record in episode_manifest),
        "visibility_review_sha256": sha256(annotations_path.read_bytes()).hexdigest(),
    }
    write_json(out / "dataset_summary.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=SPEC)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--review", action="store_true")
    modes.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    spec = read_json(args.config)
    if args.review:
        review(args.out, spec)
    else:
        package(args.out, spec, args.annotations)


if __name__ == "__main__":
    main()
