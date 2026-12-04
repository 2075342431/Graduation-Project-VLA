"""Verify the ordered mission from event order, parking metrics and frozen probes."""

import argparse
import json
from pathlib import Path

import h5py


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(run, early):
    events = read(run / "events.json")
    metric = read(run / "sequence_metrics.json")
    intent = read(run / "agent_plan.json")
    names = [event["event"] for event in events]
    first_inspected = names.index("inspection_completed")
    first_parking = names.index("parking_phase_armed")
    first_navigation = names.index("navigation_goal_sent")
    legs = [event for event in events if event["event"] == "navigation_goal_sent"]
    assert len(legs) == 4 and sum(event["phase"] == "inspection" for event in legs) == 2
    assert [event["leg"] for event in legs] == ["irrigation_approach", "irrigation_passage", "supply_approach", "supply_park"]
    assert first_navigation < first_inspected < first_parking
    assert first_parking < events.index(legs[2])
    hits = [(i, event) for i, event in enumerate(events) if event["event"] == "visual_confirmed"]
    assert any(i < first_inspected and event["landmark"] == "irrigation" and event["active"] for i, event in hits)
    assert any(i > first_parking and event["landmark"] == "supply" and event["active"] for i, event in hits)
    if early:
        assert any(i < first_navigation and event["landmark"] == "supply" and not event["active"] for i, event in hits)
    assert intent["status"] == "ready" and [step["candidates"] for step in intent["resolved"]] == [["irrigation"], ["supply"]]
    assert metric["success"] and metric["irrigation_passed"]
    assert not metric["obstacle_contact"] and metric["guard_center_samples"] == 0
    assert metric["final_distance_m"] <= 0.35 and metric["park_hold_s"] >= 1.0
    episode, = (run / "collection").glob("*.h5")
    with h5py.File(episode) as data:
        assert data.attrs["scene_id"] == metric["scene_id"]
        stamps = data["t"][:]
        assert 0 < metric["visual_frames"] <= len(stamps)
        for _, event in hits:
            assert abs(float(stamps[event["frame"]]) - event["frame_time_s"]) < 0.00001
    return {
        "start_world": events[0]["starting_pose"], "parser": intent["parser"], "metrics": metric,
        "time_until_parking_stage_s": events[first_parking]["time_s"] - metric["sim_start_s"],
        "navigation_goals": [event["leg"] for event in legs],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fixed", default="fixed")
    cli.add_argument("--language", default="language")
    cli.add_argument("--early", default="early_shed")
    args = cli.parse_args()
    result = {tag: audit(args.out / folder, tag == "early") for tag, folder in (
        ("fixed", args.fixed), ("language", args.language), ("early", args.early),
    )}
    assert result["fixed"]["start_world"] == result["language"]["start_world"]
    assert result["language"]["parser"]["source"] == "DeepSeek"
    reverse = args.out / "reversed_order"
    assert read(reverse / "agent_plan.json")["status"] != "ready" and not (reverse / "collection").exists()
    result["diagnostics"] = read(args.out / "diagnostics.json")
    (args.out / "verified_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for label, trial in result.items():
        if "metrics" in trial:
            m = trial["metrics"]
            print(label, m["path_length_m"], m["final_distance_m"], m["park_hold_s"],
                  m["early_supply_confirmed_at_sim_s"], trial["time_until_parking_stage_s"])


if __name__ == "__main__":
    main()
