"""Resolve one parking request and optionally execute it in the isolated V7 simulator."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from agent import CONFIG, DEFAULT_MEMORY, ROOT, load_memory, resolve


def write_json(path, body):
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    request = parser.add_mutually_exclusive_group(required=True)
    request.add_argument("--target", choices=["supply", "irrigation", "north_barn"])
    request.add_argument("--instruction")
    parser.add_argument("--memory", type=Path, default=DEFAULT_MEMORY)
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--pose-map", type=float, nargs=3, metavar=("X", "Y", "YAW"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.pose_map and not args.plan_only:
        parser.error("--pose-map 只用于无动作的方向对照")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    navigation = json.loads((args.setup / "navigation.json").read_text(encoding="utf-8"))
    if navigation["scene_id"] != config["scene_id"]:
        raise ValueError("导航地图与记忆库使用不同的场景")
    documents, words, frames = load_memory(args.memory, config)
    args.out.mkdir(parents=True, exist_ok=False)
    plan = resolve(args.target, args.instruction, args.pose_map, config, documents, words)
    write_json(args.out / "agent_plan.json", plan)
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.plan_only or plan["status"] != "ready":
        return 0 if args.plan_only else 2

    import rclpy
    from vision import VisualConfirmation

    # Import the existing parking evaluator by its package-qualified path to
    # distinguish it from the retrieval evaluator used by agent.py.
    sys.path.insert(0, str(ROOT / "scripts"))
    from research.v7_nav2.evaluate import Collector, FIXTURE, run

    task, = json.loads(FIXTURE.read_text(encoding="utf-8"))["tasks"]
    task.pop("centerline")
    task["name"] = "v7_a_agent_park_v1"
    task["scene_id"] = config["scene_id"]
    if args.instruction:
        task["instruction"] = args.instruction
    visual = VisualConfirmation(args.memory, frames, config, plan["selected_landmark"], args.device)
    opts = SimpleNamespace(out=str(args.out / "collection"), fps=4, no_scan=False, depth=False)
    rclpy.init(args=["--ros-args", "-p", "use_sim_time:=true"])
    node = Collector(opts)
    node.destroy_publisher(node.cmd_pub)
    try:
        if not node.spin_until(lambda: node.latest_odom is not None, 8, wall_guard=30):
            raise RuntimeError("未收到 V7 桥接 /odom")
        return run(node, task, args.out, navigation=navigation, vision=visual)
    finally:
        write_json(args.out / "visual_trace.json", visual.records)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
