"""Align camera, actual pose, VLA predictions and memory observations."""
from base64 import b64encode
from hashlib import file_digest
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
from PIL import Image

root = Path(__file__).parent
survey_root = Path("data/qa/v8_a_row1_south_packing_1jcovfwj")
survey = json.loads((survey_root / "survey.json").read_text())
survey["scene_id"] = json.loads((root/"visual.json").read_text())["scene_id"]
guards = [[*b[:2], *b[3:5]] for name, b in json.loads((root / "baseline_colliders.json").read_text()).items()
          if name.startswith("/World/Obstacles/v8_trellis_rail_")]
checkpoint = json.loads((root / "checkpoint.json").read_text())
with Path(checkpoint["path"]).open("rb") as source:
    assert file_digest(source, "sha256").hexdigest() == checkpoint["sha256"]

matrix = {r["id"]: r for r in json.loads((root/"matrix.json").read_text())}
cases = {}
checked = {}
for run_name in sys.argv[1:]:
    run = root / run_name
    checkpoint = json.loads((run / "checkpoint.json").read_text())
    with Path(checkpoint["path"]).open("rb") as source:
        assert file_digest(source, "sha256").hexdigest() == checkpoint["sha256"]
    score = json.loads((run / "metrics.json").read_text())
    score["checkpoint"] = checkpoint
    assert score["driver"] == "policy" and score["destination_prim"] in ("/World/Landmarks/NorthBarn","/World/Landmarks/PackingBarn")
    before = score["initial_sim_s"]
    duration = score["active_sim_s"]
    if score["status"] == "succeeded":
        assert score["exit_verified"] and score["row1_south_entry"] and score["parking_gate"]
        assert all(item["covered"] for item in score["coverage"].values())
        assert not score["obstacle_contact"]
        assert score["final_distance_m"] <= .37 and score["final_heading_error_deg"] <= 15.
        assert score["stop_hold_s"] >= 1.
    frames = []
    with h5py.File(score["episode"]) as h5:
        assert h5.attrs["scene_id"] == score["scene_id"] == survey["scene_id"]
        times = h5["t"][:] - before
        indexes = np.flatnonzero((times >= -.1) & (times <= duration + .12))
        assert len(indexes) > 0
        indexes = np.unique(np.r_[indexes[::max(1, math.ceil(len(indexes)/220))], indexes[-1]])
        for i in indexes:
            with Image.open(BytesIO(bytes(h5["rgb_jpeg"][i]))) as frame:
                jpeg = BytesIO()
                frame.thumbnail((768, 432))
                frame.convert("RGB").save(jpeg, format="JPEG", quality=69, optimize=True)
            frames.append([round(max(0., float(times[i])), 3), b64encode(jpeg.getvalue()).decode("ascii")])
        odom = h5["odom"][:]
        odom = odom[(odom[:, 0] >= before - .08) & (odom[:, 0] <= before + duration + .25)]
        assert len(odom)
        distance = float(np.linalg.norm(np.diff(odom[:, 1:3], axis=0), axis=1).sum())
        path = odom[::4, :4].copy()
        path[:, 0] = np.maximum(0., path[:, 0]-before)
    predictions = []
    candidate_counts = []
    with (run / "predictions.jsonl").open() as trace:
        for line in trace:
            record = json.loads(line)
            elapsed = record["sim_s"] - before
            if not 0 <= elapsed <= duration + .10:
                continue
            x,y,yaw = record["pose"]
            c,s = math.cos(yaw), math.sin(yaw)
            curves = [[[round(x+c*a-s*b,3), round(y+s*a+c*b,3)] for a,b in points]
                      for points in record["candidates"]]
            predictions.append([round(elapsed,3), [x,y], curves, record["selected"]])
            candidate_counts.append(len(curves))
    assert predictions and frames
    memory_path = run / "memory_update.json"
    memory = json.loads(memory_path.read_text()) if memory_path.exists() else None
    if memory is not None:
        assert memory["added"] == len(memory["new_records"])
        assert memory["episode"] == score["episode"]
    for item in score["correction_events"]:
        if item["type"] == "cloud_request":
            for key in ("current_image", "historical_image"):
                item[key+"_jpeg"] = b64encode((run/item[key]).read_bytes()).decode("ascii")
    score.pop("trajectory")
    score["actual_distance_m"] = distance
    score["predictions"] = {"samples": len(predictions), "counts_per_sample": sorted(set(candidate_counts))}
    score["path_source"] = "simulator_odometry"
    cases[run_name] = {
        "label": matrix[run_name]["block"] + " · " + {
            "baseline": "基线", "memory": "只开记忆", "cloud": "只开 DeepSeek", "both": "两者都开","geo":"几何短前视","fork":"转场改道",
        }[matrix[run_name]["arm"]],
        "trial": matrix[run_name],
        "score": score, "frames": frames, "path": path.round(3).tolist(), "predictions": predictions,
        "memory": memory,
    }
    checked[run_name] = {
        "score": score,
        "memory": {k: v for k,v in memory.items() if k != "new_records"} if memory is not None else None,
    }

(root / "replay_payload.json").write_text(json.dumps({"survey": survey,"guards": guards,"cases": cases},
                                                      ensure_ascii=False, separators=(",", ":")))
(root / "verified_summary.json").write_text(json.dumps({"runs": checked},
                                                        ensure_ascii=False, indent=2))
for name, case in checked.items():
    score=case["score"]
    print(name, score["status"], round(score["active_sim_s"],1), round(score["actual_distance_m"],1),
          sum(item["covered"] for item in score["coverage"].values()), score["final_distance_m"],
          score["final_heading_error_deg"], score["stop_hold_s"], score["obstacle_contact"], score["predictions"])
