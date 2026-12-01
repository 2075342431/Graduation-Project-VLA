"""用 Blender 把单株 GLB/glTF/FBX 转为米制 Z-up USD。

运行 blender --background --python-exit-code 1 --python 此文件 -- --help。
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector


def point_data(obj):
    return [tuple(obj.matrix_world @ v.co) for v in obj.data.vertices]


def bounds(points):
    axes = list(zip(*points))
    lo = [min(axis) for axis in axes]
    hi = [max(axis) for axis in axes]
    return {"min": lo, "max": hi, "dimensions": [b - a for a, b in zip(lo, hi)]}


def inspect_mesh(obj, points):
    data = obj.data
    return {"name": obj.name, **bounds(points),
            "triangles": sum(len(face.vertices) - 2 for face in data.polygons),
            "materials": [material.name for material in data.materials if material],
            "uv_layers": [layer.name for layer in data.uv_layers]}


def import_meshes(source, exclude):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = source.suffix.lower()
    if suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(source))
    else:
        raise ValueError("请选择 GLB、glTF 或 FBX")
    bpy.context.view_layer.update()
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.vertices]
    excluded = [obj.name for obj in meshes if any(p.search(obj.name) for p in exclude)]
    selected = [obj for obj in meshes if obj.name not in excluded]
    if not selected:
        raise ValueError("导入后没有可导出的网格")
    return selected, excluded


def remove_islands_below(obj, cutoff):
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        pending = set(mesh.verts)
        discard = []
        while pending:
            first = pending.pop()
            component = [first]
            for vertex in component:
                for edge in vertex.link_edges:
                    other = edge.other_vert(vertex)
                    if other in pending:
                        pending.remove(other)
                        component.append(other)
            if max((obj.matrix_world @ v.co).z for v in component) < cutoff:
                discard.extend(component)
        if discard:
            bmesh.ops.delete(mesh, geom=discard, context="VERTS")
            mesh.to_mesh(obj.data)
        return len(discard)
    finally:
        mesh.free()


def normalize(meshes, anchor, scale, xy_scale):
    pose = Matrix.Diagonal(Vector((scale * xy_scale, scale * xy_scale, scale, 1))) @ (
        Matrix.Translation(-Vector(anchor)))
    root = bpy.data.objects.new("Plant", None)
    bpy.context.collection.objects.link(root)
    matrices = [obj.matrix_world.copy() for obj in meshes]
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    for obj, matrix in zip(meshes, matrices):
        obj.parent = root
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = Matrix.Identity(4)
        obj.data = obj.data.copy()
        obj.data.transform(pose @ matrix)
        obj.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.context.view_layer.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, help="全新的资产子目录")
    parser.add_argument("--inspect", action="store_true", help="列出源网格与 Blender 世界坐标尺寸")
    parser.add_argument("--exclude", action="append", default=[], help="按网格名正则排除盆、地台等物件")
    parser.add_argument("--anchor", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="导入 Blender 后的接地点；默认使用最低 2% 顶点的 XY 中位数与最低 Z")
    parser.add_argument("--height", type=float, help="按给定高度等比例缩放")
    parser.add_argument("--xy-scale", type=float, default=1.0, help="额外水平比例，用于校准种植株形")
    parser.add_argument("--drop-islands-below", nargs=2, action="append", default=[], metavar=("MESH_REGEX", "Z"),
                        help="按网格名删除完全低于导入高度 Z 的孤立部分，例如落果")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not args.inspect and (args.out is None or args.out.exists()):
        parser.error("请为转换指定尚不存在的 --out")
    source_path = args.source.resolve()
    meshes, excluded = import_meshes(source_path, [re.compile(pattern) for pattern in args.exclude])
    points = [point_data(obj) for obj in meshes]
    all_points = [point for part in points for point in part]
    source = bounds(all_points)
    report = {"source_format": source_path.suffix.lower(), "source_name": source_path.name,
              "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
              "blender_version": bpy.app.version_string, "import_axes": "Z-up (Blender)",
              "source_imported_bounds_m": source,
              "source_meshes": [inspect_mesh(obj, pts) for obj, pts in zip(meshes, points)],
              "excluded_meshes": excluded}
    if args.inspect:
        print("AGRIGEN_ASSET_REPORT " + json.dumps(report, ensure_ascii=False), flush=True)
        return
    if args.drop_islands_below:
        edits = []
        for pattern, z in args.drop_islands_below:
            matched = [obj for obj in meshes if re.search(pattern, obj.name)]
            if not matched or not math.isfinite(float(z)):
                raise ValueError(f"无效网格名或裁剪高度 {pattern!r} {z!r}")
            edits.extend({"mesh": obj.name, "cutoff_m": float(z),
                          "removed_vertices": remove_islands_below(obj, float(z))} for obj in matched)
        report["island_removal"] = edits
        meshes = [obj for obj in meshes if obj.data.polygons]
        all_points = [point for obj in meshes for point in point_data(obj)]
        source = bounds(all_points)
    source_height = source["dimensions"][2]
    if not math.isfinite(source_height) or source_height <= 0:
        raise ValueError("植株高度无效")
    scale = args.height / source_height if args.height is not None else 1.0
    if scale <= 0 or not math.isfinite(scale) or args.xy_scale <= 0 or not math.isfinite(args.xy_scale):
        raise ValueError("目标高度或水平比例无效")
    z0 = source["min"][2]
    base = [p for p in all_points if p[2] <= z0 + 0.02 * source_height]
    anchor = args.anchor or [statistics.median(p[i] for p in base) for i in (0, 1)] + [z0]
    if not all(math.isfinite(value) for value in anchor):
        raise ValueError("接地点坐标无效")
    normalize(meshes, anchor, scale, args.xy_scale)
    normalized = [point_data(obj) for obj in meshes]
    all_points = [point for part in normalized for point in part]
    report["normalized_bounds_m"] = bounds(all_points)
    report["normalized_meshes"] = [inspect_mesh(obj, pts) for obj, pts in zip(meshes, normalized)]
    report["anchor_before_normalization_m"] = anchor
    report["scale_applied"] = scale
    report["xy_scale_applied"] = args.xy_scale
    report["radius_m"] = max(math.hypot(*p[:2]) for p in all_points)
    report["above_ground_radius_at_or_below_m"] = {
        str(z): max((math.hypot(*p[:2]) for p in all_points if -1e-6 <= p[2] <= z),
                    default=0.0) for z in (0.08, 0.15, 0.35, 0.75, 0.8)
    }
    report["output_axes"] = "Z-up, metres"
    report["triangles"] = sum(len(face.vertices) - 2 for obj in meshes for face in obj.data.polygons)
    args.out.mkdir(parents=True)
    result = bpy.ops.wm.usd_export(filepath=str((args.out / "plant.usdc").resolve()),
                                   selected_objects_only=True, export_materials=True,
                                   generate_preview_surface=True, export_textures_mode="NEW",
                                   relative_paths=True)
    if "FINISHED" not in result:
        raise RuntimeError("Blender USD 导出失败")
    report["files"] = {p.relative_to(args.out).as_posix(): p.stat().st_size
                       for p in sorted(args.out.rglob("*")) if p.is_file()}
    (args.out / "conversion.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
