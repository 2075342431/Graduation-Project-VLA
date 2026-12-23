"""Compare orchard Stop and waypoint predictions on identical archived observations."""

import argparse
import json
import math
import statistics
from pathlib import Path

import h5py
import torch
from PIL import Image

from fit_orchard_stop_pilot import dynamic_supervision, observation, side, tracked_point
from orchard_condition_head import Head, tensors
from vla.backbones.qwen3vl import Qwen3VLBackbone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="label=checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = {}
    for value in args.model:
        label, path = value.split("=", 1)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        head = Head().cuda().eval()
        head.load_state_dict(saved["state_dict"])
        models[label] = (head, saved["group"])
    fit = json.loads((args.prior / "fit.json").read_text())
    _, dynamic = dynamic_supervision(args.prior / "episodes")
    sizes = {"unique_rows": fit["train_rows"], "positive": fit["train_stop_positive"],
             "negative": fit["train_rows"]-fit["train_stop_positive"],
             "with_waypoints": fit["train_waypoint_rows"],
             "dynamic_positive": sum(a["stop_positive"] for a in dynamic),
             "dynamic_n": fit["dynamic_train_rows"],
             "epoch_sampling": "uniform without replacement; each row once",
             "positive_BCE_weight": (fit["train_rows"]-fit["train_stop_positive"])/fit["train_stop_positive"],
             "stop_loss_multiplier": .25, "waypoint_smooth_l1_scale_m": .25}
    backbone = Qwen3VLBackbone()
    comparisons = []
    with torch.inference_mode():
        for archive in sorted((args.prior / "eval_aggregated").glob("pair03_*_eval.h5")):
            with h5py.File(archive, "r") as data:
                config = json.loads(data.attrs["task_config"])
                labels = [json.loads(row) for row in data["ticks"].asstr()[:]]
                frames = [i for i, row in enumerate(labels)
                          if row["stop_probability"] is not None
                          and .45 <= math.dist(row["pose_xy_yaw"][:2], config["goal"][:2]) <= .85]
                active = torch.tensor([side(config["name"])], device="cuda")
                for i in frames:
                    r = labels[i]
                    feat = observation(backbone, Image.fromarray(data["rgb"][i]), data["scan"][i], r["vx_vy_w"][0])
                    result = {}
                    for label, (head, group) in models.items():
                        y = head(*tensors([feat], active, group))[0]
                        wp = y[:20].reshape(10, 2).cpu().numpy()
                        look, j = tracked_point(wp)
                        result[label] = {"stop_probability": float(y[20].sigmoid()),
                                         "waypoints_xy": wp.tolist(), "lookahead_xy": look.tolist(),
                                         "lookahead_index": float(j)}
                    comparisons.append({"task": config["name"], "frame": i, "sim_s": r["sim_s"],
                                        "distance_m": math.dist(r["pose_xy_yaw"][:2], config["goal"][:2]),
                                        "bumper_vx_m_s": r["vx_vy_w"][0], "observed_stop": r["stop_probability"],
                                        "model_outputs": result})
    bands = {}
    for lo, hi in ((.45, .60), (.60, .85)):
        samples = [r for r in comparisons if lo <= r["distance_m"] < hi]
        if not samples:
            continue
        bands[f"{lo}-{hi}"] = {"n": len(samples)}
        for group in models:
            values = [r["model_outputs"][group] for r in samples]
            bands[f"{lo}-{hi}"][group] = {
                "p_ge_threshold": sum(r["stop_probability"] >= .5 for r in values),
                "p_median": statistics.median(r["stop_probability"] for r in values),
                "first_waypoint_x_median_m": statistics.median(r["waypoints_xy"][0][0] for r in values),
                "abs_lookahead_y_median_m": statistics.median(abs(r["lookahead_xy"][1]) for r in values),
            }
    with args.out.open("x") as output:
        json.dump({"reference_supervision": sizes, "dynamic_supervision": dynamic,
                   "bands": bands, "same_observations": comparisons}, output, indent=2, allow_nan=False)
    print(bands, flush=True)


if __name__ == "__main__":
    main()
