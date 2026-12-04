"""Run archived lookalike and controlled localization-error probes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import h5py
import numpy as np

from planning import AGENT_CONFIG, DEFAULT_MEMORY, ROOT, load_memory
from evaluate import align_pose, sha256
from vision import LandmarkBank, matches_target

DEFAULT_STRESS = ROOT / "data/qa/v7_a_incremental_memory_vl4ftdws"


def lookalike_check(directory):
    config = json.loads(AGENT_CONFIG.read_text(encoding="utf-8"))
    _, _, references = load_memory(DEFAULT_MEMORY, config)
    bank = LandmarkBank(DEFAULT_MEMORY, references)
    info = json.loads((directory / "frame_index.json").read_text(encoding="utf-8"))
    stage6 = json.loads((directory / "capture_spec.json").read_text(encoding="utf-8"))
    archive = ROOT / stage6["source_survey"]
    with h5py.File(archive) as source:
        survey_map = source["base_pose_map_xy_yaw"][:]
        survey_world = source["sim_odom_pose_xy_yaw_audit"][:]
    with np.load(directory / "incremental_embeddings.npz") as fresh:
        snapshots = fresh["features"]
        metadata = json.loads(fresh["metadata"].item())
    if metadata["checkpoint_sha256"] != bank.checkpoint_sha256 or metadata["input_sha256"] != sha256(directory / "incremental_images.h5"):
        raise ValueError("视觉误认回放的图像或编码器版本不一致")

    stats = []
    for row in info:
        if row["split"] != "test" or row["category"] != "negative":
            continue
        pose = align_pose(np.asarray(row["xy_yaw"]), survey_map, survey_world)
        scores = bank.scores_from_vector(snapshots[row["frame"]], pose)
        best = max(scores, key=lambda name: scores[name]["cosine"])
        approved = matches_target(scores, best, bank.threshold, config["visual_confirmation"])
        stats.append({
            "episode": row["episode"], "archive": row["source_archive"], "frame": row["source_frame"],
            "description": row["review"], "winner": best, "winner_score": scores[best],
            "passes_single_frame_gate": bool(approved),
        })
    return {
        "threshold": bank.threshold, "frames": stats,
        "accepted": sum(row["passes_single_frame_gate"] for row in stats),
        "tested": len(stats), "episodes": len({row["episode"] for row in stats}),
    }


def pose_stress(directory):
    trial = json.loads((directory / "incremental_results.json").read_text(encoding="utf-8"))
    episodes = defaultdict(list)
    for case in trial["test_predictions"]:
        if case["kind"] == "row":
            episodes[case["episode"]].append(case)
    rows = []
    for episode, evidence in episodes.items():
        truth = evidence[0]["expected"]
        hypotheses = [frame["predictions"]["image"]["new_memory"][0]["place"] for frame in evidence]
        pose = [frame["predictions"]["offset_position"]["pose_only"][0]["place"] for frame in evidence]
        if len(hypotheses) != 3:
            raise ValueError(f"诊断需要三帧冻结查询 {episode}")
        position_winner, position_votes = Counter(pose).most_common(1)[0]
        proposed = hypotheses[0] if len(set(hypotheses)) == 1 else None
        rows.append({
            "episode": episode, "truth": truth, "pose_votes": pose, "biased_pose": position_winner,
            "visual_votes": hypotheses, "proposed": proposed,
            "corrected_pose_error": position_votes >= 2 and position_winner != truth and proposed == truth,
        })
    return {
        "rows": rows, "episodes": len(rows),
        "biased_pose_correct": sum(row["biased_pose"] == row["truth"] for row in rows),
        "consistent_visual_correct": sum(row["proposed"] == row["truth"] for row in rows),
        "consistent_visual_wrong": sum(row["proposed"] is not None and row["proposed"] != row["truth"] for row in rows),
        "unconfirmed": sum(row["proposed"] is None for row in rows),
        "corrected_pose_errors": sum(row["corrected_pose_error"] for row in rows),
        "offset": trial["pose_error_test"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, default=DEFAULT_STRESS)
    args = cli.parse_args()
    result = {"lookalike": lookalike_check(args.reference), "pose_stress": pose_stress(args.reference)}
    (args.out / "diagnostics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "lookalikes": {k: v for k, v in result["lookalike"].items() if k != "frames"},
        "pose_stress": {k: v for k, v in result["pose_stress"].items() if k != "rows"},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
