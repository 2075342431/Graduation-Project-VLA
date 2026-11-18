"""Generate language-conditioned tasks from layout JSONs.

Tasks are derived from the same GT used by the scene builder and map generator,
so spawn, goal, centerline and stop zone never drift from the rendered layout.

    python scripts/gen_tasks.py --split train
    python scripts/gen_tasks.py --split val --family orchard
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FOLLOW_AISLE = [
    ("沿当前果树行间的通道一直向前，到地头停下。",
     "Follow the current orchard alley straight ahead and stop at the headland."),
    ("保持在这条行间通道里向前行驶，到地头停住。",
     "Keep driving down this orchard alley and come to a stop at the end of the row."),
    ("顺着两排果树之间的通道直行，走到地头就停。",
     "Go straight along the alley between the tree rows and stop when you reach the headland."),
]
STOP_TREE_LEFT = [
    ("沿通道向前，停在第{ordinal}棵树的左侧。",
     "Drive along the alley and stop on the left side of tree {ordinal}."),
    ("向前开到第{ordinal}棵树旁边，在树的左边停下。",
     "Go forward to tree {ordinal} and stop beside it on its left side."),
    ("在通道里前进，到第{ordinal}棵树时靠左侧停车。",
     "Move down the alley and pull up on the left of tree {ordinal}."),
]
STOP_TREE_RIGHT = [
    ("沿通道向前，停在第{ordinal}棵树的右侧。",
     "Drive along the alley and stop on the right side of tree {ordinal}."),
    ("向前开到第{ordinal}棵树旁边，在树的右边停下。",
     "Go forward to tree {ordinal} and stop beside it on its right side."),
    ("在通道里前进，到第{ordinal}棵树时靠右侧停车。",
     "Move down the alley and pull up on the right of tree {ordinal}."),
]
FOLLOW_FURROW = [
    ("沿当前垄沟一直向前，到地头停下。",
     "Follow the current furrow straight ahead and stop at the headland."),
    ("保持在这条垄沟里向前行驶，走到地头停住。",
     "Keep driving down this furrow and stop at the end of the field."),
    ("顺着垄沟直行，到前方地头就停。",
     "Go straight along the furrow and stop when you reach the headland."),
]
STOP_RIDGE_LEFT = [
    ("沿垄沟向前，停在左侧第{ordinal}条垄的起点。",
     "Drive along the furrow and stop at the start of ridge {ordinal} on your left."),
    ("向前开到左侧第{ordinal}条垄的垄头，在那里停下。",
     "Go forward to the head of ridge {ordinal} on your left and stop there."),
    ("在垄沟里前进，到左边第{ordinal}条垄的起点停车。",
     "Move down the furrow and pull up at the start of ridge {ordinal} on the left."),
]
STOP_RIDGE_RIGHT = [
    ("沿垄沟向前，停在右侧第{ordinal}条垄的起点。",
     "Drive along the furrow and stop at the start of ridge {ordinal} on your right."),
    ("向前开到右侧第{ordinal}条垄的垄头，在那里停下。",
     "Go forward to the head of ridge {ordinal} on your right and stop there."),
    ("在垄沟里前进，到右边第{ordinal}条垄的起点停车。",
     "Move down the furrow and pull up at the start of ridge {ordinal} on the right."),
]


def variant(table, ordinal, idx):
    zh, en = table[idx % len(table)]
    return zh.format(ordinal=ordinal), en.format(ordinal=ordinal)


def task_base(layout, name, instruction, instruction_zh, template, spawn, goal,
              centerline, stop_zone, target, task_type, variants=None, ordinal=None):
    variants = variants or []
    variants_zh = [v[0].format(ordinal=ordinal) if "{ordinal}" in v[0] else v[0]
                   for v in variants]
    variants_en = [v[1].format(ordinal=ordinal) if "{ordinal}" in v[1] else v[1]
                   for v in variants]
    return {
        "name": name,
        "task_type": task_type,
        "instruction": instruction,
        "instruction_zh": instruction_zh,
        "instruction_template_id": template,
        "instruction_variants_zh": variants_zh,
        "instruction_variants_en": variants_en,
        "spawn": [round(float(v), 4) for v in spawn],
        "goal": [round(float(v), 4) for v in goal],
        "centerline": [[round(float(x), 4), round(float(y), 4)] for x, y in centerline],
        "stop_zone": stop_zone,
        "target": target,
        "scene": layout["family"],
        "layout_id": layout["layout_id"],
        "layout_seed": layout["seed"],
        "layout_json": layout["layout_json"],
        "lighting_id": layout["lighting_id"],
        "split": layout["split"],
        "trajectory_id": f"{layout['layout_id']}_{name}",
        "timeout_sim": 120.0,
    }


def orchard_tasks(layout):
    tasks = []
    trees = layout["trees"]
    stop_offset = layout["params"]["stop_offset"]
    for aisle in layout["aisles"]:
        idx = aisle["index"]
        x0, x1, y = aisle["x0"], aisle["x1"], aisle["y"]
        name = f"a{idx}_follow"
        zh, en = variant(FOLLOW_AISLE, 1, idx)
        tasks.append(task_base(
            layout, name, en, zh, "follow_aisle",
            [x0, y, 0.0], [x1, y, 0.0], [[x0, y], [x1, y]],
            {"radius": 0.7, "side": "center", "target": None, "target_index": None},
            None, "follow_aisle", variants=FOLLOW_AISLE))

        # 停靠点取树朝向本通道的一侧，避免穿过树行到隔壁通道
        for side, row_key, sign in (("left", "row_left", -1.0), ("right", "row_right", +1.0)):
            row = aisle[row_key]
            if row is None:
                continue
            row_trees = sorted([t for t in trees if t["row"] == row], key=lambda t: t["col"])
            picks = sorted({len(row_trees) // 2, len(row_trees) - 1})
            for pick in picks:
                tree = row_trees[pick]
                ordinal = tree["col"] + 1
                goal_y = tree["trunk_y"] + sign * stop_offset
                table = STOP_TREE_LEFT if side == "left" else STOP_TREE_RIGHT
                zh, en = variant(table, ordinal, tree["col"] + idx)
                zone = {
                    "center": [round(tree["trunk_x"], 4), round(goal_y, 4)],
                    "radius": 0.40,
                    "side": side,
                    "target": tree["id"],
                    "target_index": ordinal,
                }
                name = f"a{idx}_stop_{side}_t{tree['col'] + 1}"
                tasks.append(task_base(
                    layout, name, en, zh,
                    f"stop_tree_{side}",
                    [x0, y, 0.0],
                    [tree["trunk_x"], goal_y, 0.0],
                    [[x0, y], [tree["trunk_x"], y], [tree["trunk_x"], goal_y]],
                    zone, tree["id"], f"stop_tree_{side}",
                    variants=table, ordinal=ordinal))
    return tasks


def field_tasks(layout):
    tasks = []
    # 停靠点以 layout 里的 stop_zones 为准：任务目标与渲染场景共用同一真值，
    # 避免两处偏移量各自维护（垄沟加宽后曾出现目标停在垄沟中线的情况）
    zones = {(z["target"], z["side"]): z for z in layout.get("stop_zones", [])}
    for furrow in layout["furrows"]:
        idx = furrow["index"]
        x0, x1, y = furrow["x0"], furrow["x1"], furrow["y"]
        name = f"f{idx}_follow"
        zh, en = variant(FOLLOW_FURROW, 1, idx)
        tasks.append(task_base(
            layout, name, en, zh, "follow_furrow",
            [x0, y, 0.0], [x1, y, 0.0], [[x0, y], [x1, y]],
            {"radius": 0.7, "side": "center", "target": None, "target_index": None},
            None, "follow_furrow", variants=FOLLOW_FURROW))

        for side, ridge_key in (("left", "ridge_left"), ("right", "ridge_right")):
            ridge_idx = furrow[ridge_key]
            ridge = layout["ridges"][ridge_idx]
            ordinal = ridge_idx + 1
            zone_src = zones[(ridge["id"], side)]
            goal_x, goal_y = zone_src["center"]
            table = STOP_RIDGE_LEFT if side == "left" else STOP_RIDGE_RIGHT
            zh, en = variant(table, ordinal, ridge_idx + idx)
            zone = {
                "center": [round(goal_x, 4), round(goal_y, 4)],
                "radius": zone_src["radius"],
                "side": side,
                "target": ridge["id"],
                "target_index": ordinal,
            }
            name = f"f{idx}_stop_{side}_r{ordinal}"
            tasks.append(task_base(
                layout, name, en, zh,
                f"stop_ridge_{side}",
                [x0, y, 0.0],
                [goal_x, goal_y, 0.0],
                [[x0, y], [goal_x, y], [goal_x, goal_y]],
                zone, ridge["id"], f"stop_ridge_{side}",
                variants=table, ordinal=ordinal))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes-dir", default="configs/scenes")
    ap.add_argument("--out", default="configs/tasks/generated")
    ap.add_argument("--split", default="train")
    ap.add_argument("--family", choices=["orchard", "field", "all"], default="all")
    args = ap.parse_args()

    scenes_dir = ROOT / args.scenes_dir
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    families = ["orchard", "field"] if args.family == "all" else [args.family]
    total = 0
    for family in families:
        layouts = []
        for path in sorted(scenes_dir.glob(f"{family}_s*.json")):
            layout = json.loads(path.read_text())
            if layout.get("split") == args.split:
                layouts.append(layout)
        tasks = []
        for layout in layouts:
            tasks.extend(orchard_tasks(layout) if family == "orchard" else field_tasks(layout))
        if not tasks:
            print(f"{family}/{args.split}: no layouts", flush=True)
            continue
        payload = {
            "family": family,
            "split": args.split,
            "layouts": [l["layout_id"] for l in layouts],
            "timeout_sim": 120.0,
            "tasks": tasks,
        }
        out = out_dir / f"{family}_{args.split}.json"
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        total += len(tasks)
        print(f"{family}/{args.split}: {len(layouts)} layouts, {len(tasks)} tasks -> {out}",
              flush=True)
    print(f"total {total} tasks", flush=True)


if __name__ == "__main__":
    main()
