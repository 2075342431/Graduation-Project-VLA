"""按需镜像 Isaac 6.0 官方植被资产（USD + MDL + 纹理）。

只下载 build_layout.py 用到的品种，避免把 Vegetation 全量 4.5 GB 拉下来。
资源来自公开 CDN：
    Assets/Isaac/6.0/NVIDIA/Assets/Vegetation/<Shrub|Trees>/...

用法：
    scripts/fetch_vegetation.sh
    scripts/fetch_vegetation.sh --force
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
KEY_ROOT = "Assets/Isaac/6.0/NVIDIA/Assets/Vegetation/"
DST_ROOT = ROOT / "assets" / "mirror" / "NVIDIA" / "Assets" / "Vegetation"
MANIFEST = DST_ROOT / "manifest.json"

ASSETS = {
    "Shrub": [
        "Switchgrass",
        "Grass_Short_A",
        "Grass_Short_C",
        "Grass_Trimmed_B",
        "Lupin",
        "Meadowlark",
        "Barberry",
        "Prairie_Dropseed",
    ],
    "Trees": [
        "Black_Oak",
        "Red_Maple",
    ],
}

TEXTURE_RE = re.compile(r'"([^"]+\.(?:png|jpg|jpeg|exr|hdr|tif|tga))"', re.IGNORECASE)
MDL_RE = re.compile(r'"([^"]+\.mdl)"', re.IGNORECASE)


def key_to_path(key: str) -> Path:
    rel = key[len(KEY_ROOT):] if key.startswith(KEY_ROOT) else key.split("Assets/Isaac/6.0/", 1)[-1]
    return DST_ROOT / rel


def download(key: str, force: bool = False) -> tuple[str, int]:
    dst = key_to_path(key)
    if dst.exists() and dst.stat().st_size > 0 and not force:
        return key, dst.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    url = BASE + urllib.parse.quote(key, safe="/")
    with urllib.request.urlopen(url, timeout=180) as r, tmp.open("wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dst)
    return key, dst.stat().st_size


def resolve_dep(key: str, rel: str) -> str | None:
    if not rel or rel.startswith("//") or rel.startswith("mdl:"):
        return None
    if rel.startswith("/"):
        # 绝对路径按 Vegetation 根目录解释
        return KEY_ROOT + rel.lstrip("/")
    base = posixpath.dirname(key)
    dep = posixpath.normpath(posixpath.join(base, rel))
    if not dep.startswith(KEY_ROOT):
        print(f"  skip out-of-tree dependency {rel!r} from {key}", flush=True)
        return None
    return dep


def deps_of(key: str, local: Path) -> list[str]:
    deps: list[str] = []
    suffix = local.suffix.lower()
    if suffix in (".usd", ".usda", ".usdz"):
        try:
            from pxr import Sdf, Usd, UsdShade

            stage = Usd.Stage.Open(str(local))
            raw: set[str] = set()
            for prim in stage.Traverse():
                for attr in prim.GetAttributes():
                    try:
                        value = attr.Get()
                        if isinstance(value, Sdf.AssetPath) and value.path:
                            raw.add(value.path)
                    except Exception:
                        pass
                if prim.IsA(UsdShade.Shader):
                    for inp in UsdShade.Shader(prim).GetInputs():
                        try:
                            value = inp.Get()
                            if isinstance(value, Sdf.AssetPath) and value.path:
                                raw.add(value.path)
                        except Exception:
                            pass
            for rel in sorted(raw):
                dep = resolve_dep(key, rel)
                if dep:
                    deps.append(dep)
        except Exception as exc:
            print(f"  WARN cannot parse {local.name}: {exc}", flush=True)
    elif suffix == ".mdl":
        try:
            text = local.read_text(encoding="utf-8", errors="ignore")
            rels = set(TEXTURE_RE.findall(text)) | set(MDL_RE.findall(text))
            for rel in sorted(rels):
                dep = resolve_dep(key, rel)
                if dep:
                    deps.append(dep)
        except Exception as exc:
            print(f"  WARN cannot read {local.name}: {exc}", flush=True)
    return deps


def fetch_level(keys: list[str], force: bool) -> tuple[dict[str, int], list[str]]:
    sizes: dict[str, int] = {}
    next_keys: list[str] = []
    seen_deps: set[str] = set()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(download, k, force): k for k in keys}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                _, size = fut.result()
                sizes[key] = size
            except urllib.error.HTTPError as exc:
                print(f"  MISS {key} ({exc.code})", flush=True)
                continue
            except Exception as exc:
                print(f"  FAIL {key}: {exc}", flush=True)
                continue
            for dep in deps_of(key, key_to_path(key)):
                if dep not in seen_deps and not key_to_path(dep).exists():
                    seen_deps.add(dep)
                    next_keys.append(dep)
    return sizes, next_keys


def write_bounds() -> dict:
    """记录每个资产的包围盒（资产单位，cm），供 build_layout.py 计算缩放/落地高度。"""
    from pxr import Usd, UsdGeom

    out: dict[str, dict] = {}
    for category, names in ASSETS.items():
        for name in names:
            path = DST_ROOT / category / f"{name}.usd"
            stage = Usd.Stage.Open(str(path))
            cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            r = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
            mn, mx = r.GetMin(), r.GetMax()
            out[name] = {
                "category": category,
                "min": [round(float(mn[i]), 4) for i in range(3)],
                "max": [round(float(mx[i]), 4) for i in range(3)],
                "size": [round(float(mx[i] - mn[i]), 4) for i in range(3)],
            }
    (DST_ROOT / "bounds.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[fetch] bounds -> {(DST_ROOT / 'bounds.json').relative_to(ROOT)}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="重新下载全部文件")
    args = ap.parse_args()

    DST_ROOT.mkdir(parents=True, exist_ok=True)
    roots = [f"{KEY_ROOT}{cat}/{name}.usd" for cat, names in ASSETS.items() for name in names]

    all_sizes: dict[str, int] = {}
    level = roots
    round_no = 0
    while level:
        round_no += 1
        print(f"[fetch] level {round_no}: {len(level)} files", flush=True)
        sizes, level = fetch_level(level, args.force)
        all_sizes.update(sizes)
        print(f"[fetch] level {round_no} done: {len(sizes)} files, "
              f"{sum(sizes.values()) / 1e6:.1f} MB", flush=True)

    missing_roots = [k for k in roots if not key_to_path(k).exists()]
    if missing_roots:
        print("[fetch] ERROR missing root assets:", *missing_roots, sep="\n  ", flush=True)
        return 1

    files = {
        str(p.relative_to(DST_ROOT)): p.stat().st_size
        for p in DST_ROOT.rglob("*")
        if p.is_file() and p.name not in ("manifest.json", "bounds.json")
    }
    manifest = {
        "source": BASE + KEY_ROOT,
        "root": str(DST_ROOT.relative_to(ROOT)),
        "assets": ASSETS,
        "files": dict(sorted(files.items())),
        "total_bytes": sum(files.values()),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    write_bounds()
    print(f"[fetch] done: {len(files)} files, {sum(files.values()) / 1e6:.1f} MB",
          flush=True)
    print(f"[fetch] manifest -> {MANIFEST.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
