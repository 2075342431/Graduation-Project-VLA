"""Run the frozen T3 matrix with an extended zero-command recording tail."""
import json
import math
import os
import sys
from pathlib import Path

import rclpy
import torch
from std_msgs.msg import String

from agri_task_runtime import PhysicsMonitor
from orchard_condition_head import Head
from orchard_dynamic_rollout import Capture, stamp, trial
from vla.backbones.qwen3vl import Qwen3VLBackbone

root = Path(sys.argv[1])
layout_name = sys.argv[2]
out = root / layout_name
out.mkdir(exist_ok=False)
previous = Path("data/qa/lawanle_interventions_uBvmYvwT")
task_source = Path("data/qa/orchard_hard_negative_20261130/eval_tasks.json")
tasks = {t["name"]: t for t in json.loads(task_source.read_text())["tasks"]}
locations = {
    "Aplus": previous / "Aplus",
    "Bmatched": previous / "Bmatched",
    "Near": root / "T3_near",
    "Cmatched": root / "Cmatched",
    "Dmatched": root / "Dmatched",
}
if layout_name == "orchard_s000":
    plans = [(arm, "fresh_right", "fresh_left", "recheck") for arm in locations]
    plans += [(arm, "pair03_left", "pair03_right", "regression")
              for arm in ("Bmatched", "Near", "Cmatched", "Dmatched")]
elif layout_name == "orchard_s075":
    layout = json.loads(Path(f"configs/scenes/{layout_name}.json").read_text())
    aisle = next(a for a in layout["aisles"] if a["index"] == 1)
    # Freeze one entrance pose and both nearest-tree tasks for all weights.
    spawn = [-0.05, aisle["y"] - 0.09, 0.025]
    for side in ("left", "right"):
        zone = next(z for z in layout["stop_zones"] if z["aisle"] == 1 and z["side"] == side
                    and z["target"].endswith("_c0"))
        zone = dict(zone, radius=.40)
        name = "layout_" + side
        tasks[name] = {"name": name, "spawn": spawn, "goal": [*zone["center"], 0.0], "stop_zone": zone}
    plans = [("Bmatched", "layout_left", "layout_right", "unseen_layout"),
             ("Near", "layout_left", "layout_right", "unseen_layout"),
             ("Bmatched", "layout_right", "layout_left", "unseen_layout"),
             ("Near", "layout_right", "layout_left", "unseen_layout")]
else:
    raise SystemExit(layout_name)
assert os.environ.get("ROS_DOMAIN_ID") == "162"
(out / "protocol.json").write_text(json.dumps({"plans": plans, "tasks": {name: tasks[name] for name in
    sorted({name for row in plans for name in row[1:3]})},
    "weights": {k: str(v / "language_seed0.pt") for k, v in locations.items()},
    "tail_s": 3.2, "source": str(task_source), "layout": layout_name}, indent=2))


class MonitoredCapture(Capture):
    def __init__(self):
        super().__init__()
        self.physics = PhysicsMonitor()
        self.contact_log = []
        self.create_subscription(String, "/agri/physics", self.on_physics, 20)

    def on_physics(self, message):
        self.physics.receive(message)
        if self.physics.sample:
            self.contact_log.append(dict(self.physics.sample))


rclpy.init()
node = MonitoredCapture()
try:
    node.wait_for(lambda: node.odom is not None and node.scan is not None and node.rgb
                  and node.reset.get_subscription_count() == 1
                  and node.physics.count(layout_name, stamp(node.odom)) is not None, timeout=120)
    if any(node.count_publishers(topic) != 1 for topic in
           ("/odom", "/scan", "/camera/color/image_raw", "/agri/physics")):
        raise RuntimeError("预期单个仿真桥接")
    backbone = Qwen3VLBackbone()
    head = Head().cuda().eval()
    started = None
    for arm, name, other, split in plans:
        if arm != started:
            cp = locations[arm] / "language_seed0.pt"
            head.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True)["state_dict"])
            started = arm
        node.wait_for(lambda: node.physics.count(layout_name, stamp(node.odom)) is not None, timeout=15)
        contacts_before = node.physics.count(layout_name, stamp(node.odom))
        stem = out / f"{name}_{arm}"
        print(f"开始 {name} {arm}", flush=True)
        trial(node, head, backbone, "language", tasks[name], tasks[other], "eval",
              stem.with_suffix(".h5"), eval_tail_s=3.2)
        node.wait_for(lambda: node.physics.count(layout_name, stamp(node.odom)) is not None, timeout=15)
        contacts_after = node.physics.count(layout_name, stamp(node.odom))
        records = node.contact_log
        node.contact_log = []
        stem.with_suffix(".physics.json").write_text(json.dumps({
            "split": split, "task": name, "model": arm, "before": contacts_before,
            "after": contacts_after, "samples": records}, indent=2))
finally:
    node.destroy_node()
    rclpy.shutdown()
