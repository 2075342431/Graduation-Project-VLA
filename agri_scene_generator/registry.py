"""资产注册表及相对资源路径。"""

import hashlib
from pathlib import Path

from .config import read_yaml, require_id, require_keys, require_number


def safe_asset(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"资产引用必须位于注册表目录内: {relative!r}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"缺少资产或路径超出目录: {relative}")
    return path


def select_assets(config, registry_path):
    registry = read_yaml(registry_path)
    require_keys(registry, ("plants", "materials", "lighting", "default_variants"),
                 ("plants", "materials", "lighting"), "registry")
    crop = config["vegetation"]["crop_type"]
    species = registry["plants"].get(crop, {})
    defaults = registry.get("default_variants", {})
    if not isinstance(defaults, dict):
        raise ValueError("registry.default_variants: 需要按物种指定变体列表")
    variants = config["vegetation"]["variants"] or defaults.get(crop, sorted(species))
    if not variants:
        raise ValueError(f"registry.plants: 没有作物 {crop}")
    if not isinstance(variants, list) or len(set(variants)) != len(variants):
        raise ValueError(f"registry.default_variants.{crop}: 需要不重复的变体列表")
    context = config.get("surface", {}).get("context")
    context_variant = context["variant"] if context else None
    entries = {}
    for variant in dict.fromkeys([*variants, *([context_variant] if context_variant else [])]):
        require_id(variant, "变体")
        try:
            entry = species[variant]
        except KeyError as exc:
            raise ValueError(f"registry.plants: {crop} 没有变体 {variant}") from exc
        fields = ("author", "source", "license", "geometry", "collision",
                  "clearance_radius", "ground_offset", "color")
        require_keys(entry, (*fields, "usd", "prim", "resources"), fields, variant)
        if "usd" not in entry and crop not in ("apple_tree", "cabbage"):
            raise ValueError(f"{crop}.{variant}: 需要登记植株 USD")
        for key, values in (("geometry", ("height", "canopy_radius")),
                            ("collision", ("radius", "height"))):
            require_keys(entry[key], values, values, f"{variant}.{key}")
            for field in values:
                require_number(entry[key][field], f"{variant}.{key}.{field}", 0.001)
        require_number(entry["clearance_radius"], f"{variant}.clearance_radius",
                       entry["collision"]["radius"])
        require_number(entry["ground_offset"], f"{variant}.ground_offset")
        entries[variant] = entry
    selected = {variant: entries[variant] for variant in variants}
    material_name = config["terrain"]["material"]
    light_name = config["lighting"]["preset"]
    grass_name = config.get("orchard", {}).get("grass_material")
    cover_name = config.get("surface", {}).get("cover_material")
    try:
        material, light = registry["materials"][material_name], registry["lighting"][light_name]
        ground_cover = {name: registry["materials"][name] for name in (grass_name, cover_name) if name}
    except KeyError as exc:
        raise ValueError(f"registry: 未登记的材质或光照 {exc}") from exc
    provenance = ("author", "source", "license")
    materials = [(material_name, material), *ground_cover.items()]
    for name, entry in materials:
        require_keys(entry, (*provenance, "color", "diffuse", "roughness", "normal"),
                     (*provenance, "color"), name)
    require_keys(light, (*provenance, "dome_intensity", "sun_intensity", "sun_angle", "hdri"),
                 (*provenance, "dome_intensity", "sun_intensity", "sun_angle"), light_name)
    for field in ("dome_intensity", "sun_intensity", "sun_angle"):
        require_number(light[field], f"{light_name}.{field}", 0)
    for name, entry in [*materials, *entries.items()]:
        if not isinstance(entry["color"], list) or len(entry["color"]) != 3:
            raise ValueError(f"{name}.color: 需要三个 RGB 分量")
        for value in entry["color"]:
            require_number(value, f"{name}.color", 0, 1)
    for name, entry in [*materials, (light_name, light), *entries.items()]:
        for field in provenance:
            if not isinstance(entry[field], str) or not entry[field].strip():
                raise ValueError(f"{name}.{field}: 需要填写来源信息")
        resources = entry.get("resources", [])
        if not isinstance(resources, list) or ("resources" in entry and "usd" not in entry):
            raise ValueError(f"{name}.resources: 需要 USD 和相对资源路径列表")
    paths = set()
    for entry in (*entries.values(), material, light, *ground_cover.values()):
        paths.update(entry.get("resources", []))
        paths.update(entry[k] for k in ("usd", "diffuse", "roughness", "normal", "hdri") if k in entry)
    fingerprints = {p: hashlib.sha256(safe_asset(registry_path.parent, p).read_bytes()).hexdigest()
                    for p in sorted(paths)}
    assets = {"plants": selected, "material": material, "lighting": light, "files": fingerprints}
    if grass_name:
        if not material.get("diffuse") or not ground_cover[grass_name].get("diffuse"):
            raise ValueError("果园地表混合需要土壤与草地的漫反射贴图")
        assets["ground_cover"] = ground_cover[grass_name]
    if cover_name:
        if not material.get("diffuse") or not ground_cover[cover_name].get("diffuse"):
            raise ValueError("surface: 地表混合需要土壤与覆盖层的漫反射贴图")
        assets["surface_cover"] = ground_cover[cover_name]
    if context_variant:
        assets["context_plant"] = {"id": context_variant, **entries[context_variant]}
    return assets
