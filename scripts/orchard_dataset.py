"""Review, increment and snapshot the refined orchard expert dataset."""

import argparse
import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.new_experiment_dir import create_experiment_dir
from vla.data.orchard_baseline import OrchardPlan, fingerprint, json_bytes, load_json


@contextmanager
def lock(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(file, flags)
        yield


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(json_bytes(value))
            file.flush()
            os.fchmod(file.fileno(), 0o644)
            os.fsync(file.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


class Dataset:
    def __init__(self, root, plan):
        self.root = root
        self.plan = plan
        self.registry = root / "registry.json"
        self.objects = root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def edit(self):
        with lock(self.root / "registry.lock"):
            state = (load_json(self.registry) if self.registry.exists()
                     else {"schema_version": 1, "objects": {}, "screening": {}})
            records = state["screening"].setdefault(self.plan.revision, {})
            for digest in state["objects"].keys() - records.keys():
                self.screen(self.objects / f"{digest}.h5", records, digest)
            yield state, records
            atomic_json(self.registry, state)

    def screen(self, path, records, digest):
        slot = self.plan.matching_slot(path)
        if slot is None:
            records[digest] = {"status": "unmatched"}
            return
        try:
            accepted, metrics = self.plan.audit(path, slot)
        except (KeyError, ValueError) as exc:
            accepted, metrics = False, {"integrity_error": str(exc)}
        records[digest] = {
            "slot": slot.key, "task": slot.kind, "split": slot.split,
            "instruction": slot.task["instruction"], "metrics": metrics,
            "status": "accepted" if accepted else "rejected",
        }

    def ingest(self, inputs):
        paths = sorted({p for entry in inputs for p in
                        (entry.rglob("*.h5") if entry.is_dir() else (entry,))})
        with self.edit() as (state, records):
            for path in paths:
                try:
                    slot = self.plan.matching_slot(path)
                except OSError as exc:
                    print(f"暂无法读取 {path} ({exc})", file=sys.stderr)
                    continue
                if slot is None:
                    continue
                digest = fingerprint(path)
                if digest in state["objects"]:
                    print(f"已有 {records[digest]['status']} {slot.key} {digest[:12]}", flush=True)
                    continue
                self.screen(path, records, digest)
                destination = self.objects / f"{digest}.h5"
                if not destination.exists():
                    with tempfile.NamedTemporaryFile(dir=self.objects, prefix=".import-", delete=False) as file:
                        temporary = Path(file.name)
                    try:
                        shutil.copyfile(path, temporary)
                        if fingerprint(temporary) != digest:
                            raise RuntimeError(f"导入期间原文件发生改变 {path}")
                        temporary.chmod(0o644)
                        temporary.replace(destination)
                    finally:
                        temporary.unlink(missing_ok=True)
                elif fingerprint(destination) != digest:
                    raise ValueError(f"对象存储内容与摘要不一致 {destination}")
                state["objects"][digest] = {"origin": str(path.resolve())}
                print(f"{records[digest]['status']} {slot.key} {digest[:12]}", flush=True)

    def coverage(self, records):
        accepted = {r["slot"] for r in records.values() if r["status"] == "accepted"}
        return {key: key in accepted for key in self.plan.slots}

    def snapshot(self):
        directory = self.root / "snapshots"
        directory.mkdir(exist_ok=True)
        with self.edit() as (_, records):
            body = {
                "schema_version": 1, "protocol": self.plan.config, "protocol_revision": self.plan.revision,
                "missing": [key for key, covered in self.coverage(records).items() if not covered],
                "episodes": [dict(record, sha256=digest, file=f"objects/{digest}.h5")
                             for digest, record in sorted(records.items()) if record["status"] == "accepted"],
            }
            digest = hashlib.sha256(json_bytes(body)).hexdigest()
            path = directory / f"{digest[:16]}.json"
            manifest = dict(body, snapshot_id=digest)
            if not path.exists():
                atomic_json(path, manifest)
            elif load_json(path) != manifest:
                raise RuntimeError("数据快照摘要冲突")
        return path

    def export(self, snapshot, destination):
        record = load_json(snapshot)
        digest = record.pop("snapshot_id")
        if hashlib.sha256(json_bytes(record)).hexdigest() != digest:
            raise ValueError("数据快照摘要验证失败")
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".export-") as staging:
            output_root = Path(staging) / "episodes"
            output_root.mkdir()
            for row in record["episodes"]:
                source = self.objects / f"{row['sha256']}.h5"
                if fingerprint(source) != row["sha256"]:
                    raise ValueError(f"原始轨迹摘要验证失败 {source}")
                split_dir = output_root / row["split"]
                split_dir.mkdir(exist_ok=True)
                output = split_dir / source.name
                shutil.copyfile(source, output)
                with h5py.File(output, "r+") as file:
                    file.attrs["source_instruction"] = file.attrs["instruction"]
                    file.attrs["instruction"] = row["instruction"]
                    file.attrs["split"] = row["split"]
                    file.attrs["baseline_task"] = row["task"]
                    file.attrs["baseline_slot"] = row["slot"]
                    file.attrs["dataset_snapshot"] = digest
                    if record["protocol"]["schema_version"] == 2:
                        file.attrs["task_protocol"] = record["protocol"]["name"]
                        file.attrs["source_episode_sha256"] = row["sha256"]
            atomic_json(output_root / "manifest.json", dict(record, snapshot_id=digest))
            output_root.rename(destination)

    def update(self, args):
        env = dict(os.environ, ROS_DOMAIN_ID=str(args.ros_domain))
        with ExitStack() as guards:
            for task in sorted(set(args.only)):
                guards.enter_context(lock(self.root / f"update-{task}.lock", blocking=False))
            runs = self.root / "acquisitions"
            runs.mkdir(exist_ok=True)
            self.ingest([runs])
            with self.edit() as (_, records):
                available = self.coverage(records)
            selected = [slot for key, slot in self.plan.slots.items()
                        if not available[key] and slot.kind in args.only]
            if args.limit:
                selected = selected[:args.limit]
            groups = defaultdict(list)
            for slot in selected:
                groups[slot.speed, slot.lateral, slot.yaw].append(slot)
            if not groups:
                print("所选范围已覆盖")
            for (speed, lateral, yaw), slots in groups.items():
                with self.edit() as (_, records):
                    available = self.coverage(records)
                slots = [slot for slot in slots if not available[slot.key]]
                if not slots:
                    continue
                subprocess.run(
                    ["bash", "-c",
                     'source /isaac-sim/setup_ros_env.sh; export FASTDDS_BUILTIN_TRANSPORTS=UDPv4; '
                     'export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"; '
                     'exec /isaac-sim/python.sh "$@"',
                     "bash", __file__, "--config", str(args.config), "--root", str(self.root), "_verify"],
                    env=env, cwd=ROOT, check=True,
                )
                run = create_experiment_dir(runs, "acquisition-")
                document, metadata = self.plan.collection_documents(slots)
                atomic_json(run / "tasks.json", document)
                atomic_json(run / "metadata.json", metadata)
                print(f"补采 {', '.join(slot.key for slot in slots)}", flush=True)
                command = [str(ROOT / "scripts/collect_episodes.sh"), "--expert", "centerline",
                           "--fps", "6", "--speed", str(speed), "--lateral-offset", str(lateral),
                           "--yaw-offset", str(yaw), "--tasks", str(run / "tasks.json"), "--out", str(run)]
                try:
                    subprocess.run(command, env=env, cwd=ROOT, check=True)
                finally:
                    self.ingest([run])


def verify_bridge(scene_id):
    import json
    import rclpy
    from std_msgs.msg import String
    from capture_field_diagnostics import Capture

    rclpy.init()
    node = Capture()
    seen = {}
    node.create_subscription(String, "/agri/physics", lambda msg: seen.update(json.loads(msg.data)), 10)
    try:
        node.wait_for(lambda: node.odom is not None and node.scan is not None and node.rgb and seen, timeout=20)
        topics = ("/odom", "/scan", "/camera/color/image_raw", "/agri/physics")
        if (seen["scene_id"] != scene_id or node.reset.get_subscription_count() != 1
                or node.count_publishers("/cmd_vel") or any(node.count_publishers(topic) != 1 for topic in topics)):
            raise RuntimeError("ROS 域内的场景、桥接数或控车发布者不符合采集条件")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tasks/research/refined_orchard_baseline.json")
    parser.add_argument("--root", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("plan")
    commands.add_parser("snapshot")
    commands.add_parser("_verify")
    tasks = commands.add_parser("tasks")
    tasks.add_argument("destination", type=Path)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("inputs", nargs="+", type=Path)
    export = commands.add_parser("export")
    export.add_argument("snapshot", type=Path)
    export.add_argument("destination", type=Path)
    update = commands.add_parser("update")
    update.add_argument("--ros-domain", required=True, type=int)
    update.add_argument("--only", nargs="+", choices=("T1", "T2", "T3"), default=("T1", "T2", "T3"))
    update.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.config = args.config.resolve()
    plan = OrchardPlan(args.config, ROOT)
    if args.command == "_verify":
        verify_bridge(plan.config["scene_id"])
        return
    root = args.root or ROOT / ("data/datasets/refined_orchard_baseline"
                               if plan.config["schema_version"] == 1 else "data/datasets/refined_orchard_v2")
    dataset = Dataset(root.resolve(), plan)
    if args.command == "ingest":
        dataset.ingest(args.inputs)
    elif args.command == "snapshot":
        print(dataset.snapshot())
    elif args.command == "export":
        dataset.export(args.snapshot, args.destination)
    elif args.command == "tasks":
        args.destination.mkdir(parents=True, exist_ok=False)
        by_name = {slot.task["name"]: slot for slot in plan.slots.values()}
        document, metadata = plan.collection_documents(list(by_name.values()), evaluate=True)
        atomic_json(args.destination / "tasks.json", document)
        atomic_json(args.destination / "metadata.json", metadata)
    elif args.command == "update":
        dataset.update(args)
    else:
        with dataset.edit() as (_, records):
            coverage = dataset.coverage(records)
            for kind in ("T1", "T2", "T3"):
                matching = [key for key in coverage if key.startswith(kind + "/")]
                print(f"{kind} {sum(coverage[key] for key in matching)}/{len(matching)}")
                if args.command == "plan":
                    for key in matching:
                        if not coverage[key]:
                            print(f"  {key}")
            print(f"未验收回合 {sum(r['status'] == 'rejected' for r in records.values())}")
            if plan.config["schema_version"] == 2:
                failures = sum(len(load_json(path).get("initialization_failures", []))
                               for path in dataset.root.glob("acquisitions/*/summary.json"))
                print(f"初始化失败 {failures}")


if __name__ == "__main__":
    main()
