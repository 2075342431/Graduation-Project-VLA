"""Prepare V7 Orchard A and optionally enforce the authored crop-row boundaries."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vla.task_protocol import REFINED_V2


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def crop_strips(centers, layout, start_y, goal_y):
    width = layout["clearance"]
    limits = []
    for center in centers:
        half = (layout["main_width"] if center == layout["entry_x"] else width) / 2
        limits.append((center - half, center + half))
    outer_width = layout["pitch"] - width
    gaps = [(limits[0][0] - outer_width, limits[0][0])]
    gaps.extend((left[1], right[0]) for left, right in zip(limits, limits[1:]))
    gaps.append((limits[-1][1], limits[-1][1] + outer_width))
    return [{
        "id": f"v7_crop_strip_{index:02d}",
        "bounds_xyxy": [left, start_y, right, goal_y],
        "height_m": 0.90,
    } for index, (left, right) in enumerate(gaps, 1)]


def prepare(root, row_guards=False):
    source = root / "source"
    scene_path = source / "scenes" / "Orchard_A.usda"
    library = scene_path.parent / "assets" / "FarmLibrary.usda"
    layout_path = source / "layouts.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))["A"]
    planting_path = "/World/FieldDetails/Planting"
    mask = Usd.StagePopulationMask()
    mask.Add(planting_path)
    original = Usd.Stage.OpenMasked(str(scene_path), mask, Usd.Stage.LoadNone)
    if (layout["split"], layout["terrain"]) != ("train", "flat") or (
        original.GetDefaultPrim().GetPath() != "/World"
    ):
        raise ValueError("仅支持 V7 平地训练布局 Orchard A")

    planting = UsdGeom.PointInstancer(original.GetPrimAtPath(planting_path))
    prototypes = planting.GetPrototypesRel().GetTargets()
    positions = planting.GetPositionsAttr().Get()
    indices = planting.GetProtoIndicesAttr().Get()
    scales = planting.GetScalesAttr().Get()
    trees = [(point, float(scale[0])) for point, index, scale in zip(positions, indices, scales, strict=True)
             if prototypes[index].name in ("AppleA", "AppleB", "AppleC", "AppleD")]
    if not trees:
        raise ValueError("V7 点实例中没有找到苹果树")

    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (scene_path, library, layout_path)}
    layout_id = "agri_vln_v7_A_" + hashes[scene_path.name][:12]
    center_x, south = layout["entry_x"], layout["south"]
    start_y = south + layout["headland"] / 2
    goal_y = start_y + layout["work_length"]
    yaw = math.pi / 2
    spawn = [center_x, south - 5, yaw]
    count = layout["aisles"] // 2
    extra = (layout["main_width"] - layout["clearance"]) / 2
    centers = [center_x + lane * layout["pitch"] + (math.copysign(extra, lane) if lane else 0)
               for lane in range(-count, count + 1)]
    guard_strips = crop_strips(centers, layout, start_y, goal_y) if row_guards else []
    variant = "row_guarded" if row_guards else "t1"
    fingerprint = {"source": hashes, "crop_strips": guard_strips} if row_guards else hashes
    scene_id = f"agri_vln_v7_orchard_A_{variant}_" + hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:12]
    tasks = []
    for i, x in enumerate(centers, 1):
        tasks.append({
            "name": f"v7_a_lane_{i:02d}_follow",
            "lane_id": f"lane_{i:02d}",
            "task_type": "follow_lane", "task_protocol": REFINED_V2, "baseline_task": "T1",
            "split": "train", "spawn": [x, start_y, yaw], "goal": [x, goal_y, yaw],
            "centerline": [[x, start_y], [x, goal_y]], "timeout_sim": 100.0,
            "instruction": "Follow the orchard lane and stop at the headland.",
            "instruction_zh": "沿果树行间通道向前行驶，到地头停下。",
            "acceptance": {"goal_radius_m": 0.30, "yaw_deg": 15, "safety_front_m": 0.35},
        })

    destination = root / ("orchard_a_row_guarded" if row_guards else "orchard_a")
    if destination.exists():
        raise FileExistsError(f"保留现有场景目录，请使用新的根目录：{destination}")
    with tempfile.TemporaryDirectory(prefix=".orchard_a_", dir=root) as tmp:
        work = Path(tmp)
        stage = Usd.Stage.CreateNew(str(work / "scene.usd"))
        world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(world)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        for name in ("Robot", "CornRobot", "Physics"):
            stage.OverridePrim(f"/World/{name}").SetActive(False)
        world.GetReferences().AddReference("../source/scenes/Orchard_A.usda", "/World")
        obstacles = [{"id": "RoadsideCrate"}]
        for index, (position, scale) in enumerate(trees, 1):
            name = f"apple_trunk_{index:03d}"
            cylinder = UsdGeom.Cylinder.Define(stage, f"/World/Obstacles/{name}")
            cylinder.CreateHeightAttr(1.20)
            cylinder.CreateRadiusAttr(0.10 * scale)
            cylinder.AddTranslateOp().Set(Gf.Vec3d(position[0], position[1], position[2] + 0.50))
            cylinder.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
            obstacles.append({"id": name})
        for strip in guard_strips:
            name = strip["id"]
            left, bottom, right, top = strip["bounds_xyxy"]
            height = strip["height_m"]
            bed = UsdGeom.Cube.Define(stage, f"/World/Obstacles/{name}")
            bed.CreateSizeAttr(1.0)
            bed.AddTranslateOp().Set(Gf.Vec3d((left + right) / 2, (bottom + top) / 2, height / 2))
            bed.AddScaleOp().Set(Gf.Vec3f(right - left, top - bottom, height))
            bed.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(bed.GetPrim())
            obstacles.append({"id": name})
        stage.GetRootLayer().Save()

        identity = {"scene_id": scene_id, "base_layout_id": layout_id}
        guards = {"crop_row_guards": guard_strips} if row_guards else {}
        write_json(work / "metadata.json", {
            **identity, **guards, "schema_version": 1, "scene_type": "orchard", "seed": 0,
            "lighting_id": "v7_a_authored_day", "obstacles": obstacles,
            "navigation": {"spawn": spawn, "tasks": tasks, "parking_zones": []},
            "source_sha256": hashes,
        })
        write_json(work / "tasks.json", {
            **identity, "agri_scene_schema": 1, "metadata": "metadata.json",
            "spawn": spawn, "tasks": tasks,
        })
        work.chmod(0o755)
        work.rename(destination)
    print(f"{destination}: {scene_id}, {len(tasks)} T1, {len(trees)} trunks, {len(guard_strips)} crop strips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT / "assets" / "agri_vln_v7")
    parser.add_argument("--row-guards", action="store_true", help="生成含连续种植带碰撞体的独立场景")
    args = parser.parse_args()
    prepare(args.root.resolve(), row_guards=args.row_guards)
