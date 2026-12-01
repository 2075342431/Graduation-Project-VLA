"""生成可搬移的农业场景目录，或单独导出俯视图。"""

import argparse
import json
import tempfile
from pathlib import Path

import yaml

from .config import ASSET_PROFILES, ROOT, TEMPLATES, read_yaml, resolve_config
from .exporters.navigation import rasterize, task_document
from .generators.layout import build_scene
from .registry import select_assets
from .validation import inspect_scene


def write_yaml(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-templates", action="store_true")
    parser.add_argument("--template", choices=TEMPLATES)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int)
    asset_options = parser.add_mutually_exclusive_group()
    asset_options.add_argument("--asset-profile", choices=ASSET_PROFILES, help="默认 visual，debug 使用程序化植被")
    asset_options.add_argument("--registry", type=Path, help="自定义资产注册表")
    parser.add_argument("--export-config", type=Path)
    parser.add_argument("--out", type=Path, help="新场景目录，默认 agri_scene_generator/generated/")
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args(argv)
    if args.list_templates:
        print("\n".join(TEMPLATES))
        return 0
    if args.template is None and args.config is None:
        parser.error("请指定 --template 或 --config")
    try:
        user = read_yaml(args.config) if args.config else {}
        config = resolve_config(args.template, user, args.seed)
        profile = "custom" if args.registry else args.asset_profile or config.get("asset_profile", "visual")
        if profile == "custom" and not args.registry:
            raise ValueError("asset_profile: custom 需要 --registry 指定资产注册表")
        config["asset_profile"] = profile
        registry = args.registry or ROOT / "assets" / ASSET_PROFILES[profile]
        if args.export_config:
            with args.export_config.open("x", encoding="utf-8") as handle:
                yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
            print(args.export_config)
            return 0
        assets = select_assets(config, registry)
        config["vegetation"]["variants"] = list(assets["plants"])
        scene = build_scene(config, assets)
        issues = inspect_scene(scene)
        errors = [issue for issue in issues if issue["severity"] == "error"]
        scene["issues"] = issues

        name = config.get("template") or args.config.stem
        suffix = "_preview" if args.preview_only else ""
        directory = (args.out or ROOT / "generated" / f"{name}_seed_{config['seed']}{suffix}").resolve()
        if directory.exists():
            raise ValueError(f"输出目录已存在: {directory}，请使用 --out 指定新目录")
        directory.parent.mkdir(parents=True, exist_ok=True)
        from .exporters.preview import write_preview

        with tempfile.TemporaryDirectory(prefix=".agrigen-", dir=directory.parent) as temporary:
            work = Path(temporary) / "scene"
            work.mkdir()
            write_yaml(work / "config.yaml", config)
            write_json(work / "metadata.json", scene)
            write_preview(scene, issues, work / "preview.png")
            if not args.preview_only and not errors:
                from .exporters.usd import export_usd

                export_usd(scene, work, registry)
                if "navigation" in scene:
                    pgm, map_config = rasterize(scene)
                    (work / "map.pgm").write_bytes(pgm)
                    write_yaml(work / "map.yaml", map_config)
                    write_json(work / "tasks.json", task_document(scene))
            work.rename(directory)
        for issue in issues:
            print(f"{issue['severity']}: {issue['message']}")
        print(directory)
        return 1 if errors else 0
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(2, f"AgriGen: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
