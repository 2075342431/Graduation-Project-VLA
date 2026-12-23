"""配置展开与字段校验。"""

import copy
import math
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
TEMPLATES = ("apple_orchard", "cabbage_field", "curved_crop_rows", "modern_orchard",
             "modern_orchard_refined", "smart_farm", "harvest_greenhouse")
ASSET_PROFILES = {"visual": "registry_visual.yaml", "debug": "registry.yaml"}
DEFAULTS = {
    "seed": 42,
    "terrain": {"material": "brown_mud"},
    "vegetation": {"plants_per_row": None, "position_jitter": 0.0, "missing_rate": 0.0,
                   "scale_range": [1.0, 1.0], "yaw_range_deg": [0.0, 360.0], "variants": None},
    "lighting": {"preset": "daylight"},
}
LAYOUT_DEFAULTS = {
    "straight": {"heading_deg": 0.0, "ridge_width": 0.0, "ridge_height": 0.0},
    "arc": {"start_angle_deg": 0.0},
    "custom": {},
}
NAV_DEFAULTS = {"parking": False, "vehicle_radius": 0.42, "safety_margin": 0.10,
                "map_resolution": 0.05, "parking_radius": 0.4, "parking_offset": 0.55,
                "approach_length": 2.0, "stop_hold_s": 1.0, "stop_speed_mps": 0.05}
ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def read_yaml(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: 需要 YAML 映射")
    return data


def merge(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        old = result.get(key)
        same_kind = isinstance(old, dict) and isinstance(value, dict)
        if same_kind and key in ("layout", "navigation"):
            discriminator = "type" if key == "layout" else "mode"
            same_kind = value.get(discriminator, old.get(discriminator)) == old.get(discriminator)
        result[key] = merge(old, value) if same_kind else copy.deepcopy(value)
    return result


def require_number(value, label, lower=None, upper=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (lower is not None and value < lower) or (upper is not None and value > upper)):
        raise ValueError(f"{label}: 数值应在 [{lower}, {upper}] 内，收到 {value!r}")
    return float(value)


def require_id(value, label):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError(f"{label}: 无效 ID {value!r}")
    return value


def require_keys(data, allowed, required, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label}: 需要映射")
    unknown, missing = set(data) - set(allowed), set(required) - set(data)
    if unknown or missing:
        raise ValueError(f"{label}: 未知字段 {sorted(map(str, unknown))}，缺少字段 {sorted(missing)}")


def require_point(point, label):
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError(f"{label}: 需要 [x, y]")
    return [require_number(value, label) for value in point]


def require_paths(records, field, label):
    if not isinstance(records, list) or not records:
        raise ValueError(f"{label}: 需要至少一条路径")
    seen = set()
    for record in records:
        require_keys(record, ("id", field), ("id", field), label)
        ident = require_id(record["id"], label)
        if ident in seen:
            raise ValueError(f"{label}: 重复 ID {ident}")
        seen.add(ident)
        points = record[field]
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError(f"{ident}.{field}: 需要至少两个点")
        for point in points:
            require_point(point, f"{ident}.{field}")


def resolve_config(template=None, user=None, seed=None):
    user = user or {}
    template = template or user.get("template")
    if template is not None and template not in TEMPLATES:
        raise ValueError(f"未知模板 {template!r}")
    base = read_yaml(ROOT / "configs" / f"{template}.yaml") if template else {}
    config = merge(merge(DEFAULTS, base), user)
    if template is not None:
        config["template"] = template
    if seed is not None:
        config["seed"] = seed
    validate_config(config)
    config["layout"] = merge(LAYOUT_DEFAULTS[config["layout"]["type"]], config["layout"])
    if config.get("navigation") is not None:
        config["navigation"] = merge(NAV_DEFAULTS, config["navigation"])
    return config


def validate_config(config):
    required = ("seed", "scene_type", "terrain", "vegetation", "layout", "lighting")
    require_keys(config, (*required, "template", "navigation", "asset_profile", "orchard",
                          "surface", "beds", "farm", "greenhouse"), required, "配置")
    if "asset_profile" in config and config["asset_profile"] not in (*ASSET_PROFILES, "custom"):
        raise ValueError("asset_profile: 请选择 visual、debug 或 custom")
    if type(config["seed"]) is not int:
        raise ValueError("seed: 需要整数")
    require_id(config["scene_type"], "scene_type")
    terrain = config["terrain"]
    require_keys(terrain, ("length", "width", "material"), ("length", "width", "material"), "terrain")
    for key in ("length", "width"):
        require_number(terrain[key], f"terrain.{key}", 0.01)
    require_id(terrain["material"], "terrain.material")
    if "surface" in config:
        validate_surface(config["surface"])
    vegetation = config["vegetation"]
    fields = (*DEFAULTS["vegetation"], "crop_type", "plant_spacing")
    require_keys(vegetation, fields, fields, "vegetation")
    require_id(vegetation["crop_type"], "vegetation.crop_type")
    require_number(vegetation["plant_spacing"], "vegetation.plant_spacing", 0.01)
    require_number(vegetation["position_jitter"], "vegetation.position_jitter", 0.0)
    require_number(vegetation["missing_rate"], "vegetation.missing_rate", 0.0, 1.0)
    count = vegetation["plants_per_row"]
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("vegetation.plants_per_row: 需要正整数")
    variants = vegetation["variants"]
    if variants is not None:
        if not isinstance(variants, list) or not variants:
            raise ValueError("vegetation.variants: 需要非空 ID 列表")
        for variant in variants:
            require_id(variant, "vegetation.variants")
        if len(set(variants)) != len(variants):
            raise ValueError("vegetation.variants: ID 重复")
    for key, minimum in (("scale_range", 0.001), ("yaw_range_deg", None)):
        interval = vegetation[key]
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError(f"vegetation.{key}: 需要 [最小值, 最大值]")
        lower = require_number(interval[0], f"vegetation.{key}", minimum)
        require_number(interval[1], f"vegetation.{key}", lower)
    validate_layout(config["layout"])
    if "orchard" in config:
        validate_orchard(config)
    validate_facilities(config)
    require_keys(config["lighting"], ("preset",), ("preset",), "lighting")
    require_id(config["lighting"]["preset"], "lighting.preset")
    nav = config.get("navigation")
    if nav is not None:
        require_keys(nav, (*NAV_DEFAULTS, "mode", "lanes"), ("mode",), "navigation")
        if nav["mode"] == "manual":
            require_paths(nav.get("lanes"), "centerline", "navigation.lanes")
        elif nav["mode"] != "auto" or "lanes" in nav or config["layout"]["type"] == "custom":
            raise ValueError("navigation: 规则作物行可用 auto，自定义作物行需指定 manual 与 lanes")
        if "parking" in nav and type(nav["parking"]) is not bool:
            raise ValueError("navigation.parking: 需要布尔值")
        for key in set(NAV_DEFAULTS) & nav.keys() - {"parking"}:
            minimum = 0.0 if key in ("safety_margin", "parking_offset") else 0.001
            require_number(nav[key], f"navigation.{key}", minimum)


def validate_facilities(config):
    beds = config.get("beds")
    if beds is not None:
        fields = ("width", "height", "top_fraction")
        require_keys(beds, (*fields, "irrigation"), fields, "beds")
        require_number(beds["width"], "beds.width", .3, 4)
        require_number(beds["height"], "beds.height", .05, .72)
        require_number(beds["top_fraction"], "beds.top_fraction", .25, .88)
        if type(beds.get("irrigation", True)) is not bool:
            raise ValueError("beds.irrigation: 需要布尔值")
        if config["layout"].get("ridge_width", 0) or "orchard" in config:
            raise ValueError("beds: 独立种植床不能与旧种植垄或果园裸土带同时启用")
    farm, greenhouse = config.get("farm"), config.get("greenhouse")
    if farm and greenhouse:
        raise ValueError("farm 与 greenhouse 只能选择一种")
    if farm is not None:
        fields = ("headland_depth", "service_road_width")
        require_keys(farm, fields, fields, "farm")
        for key in fields:
            require_number(farm[key], f"farm.{key}", .5, 25)
    if greenhouse is not None:
        fields = ("inset", "wall_height", "roof_rise", "bay_spacing", "door_width", "door_height")
        require_keys(greenhouse, (*fields, "diffuse_fill"), fields, "greenhouse")
        for key, low, high in zip(fields, (.4, 2.4, .5, 1, 1.1, 1.7), (12, 8, 8, 12, 12, 6)):
            require_number(greenhouse[key], f"greenhouse.{key}", low, high)
        require_number(greenhouse.get("diffuse_fill", 0), "greenhouse.diffuse_fill", 0, 2000)
        width, depth = (config["terrain"][key] - 2 * greenhouse["inset"] for key in ("length", "width"))
        if (width < 5 or depth < greenhouse["door_width"] + 1
                or greenhouse["door_height"] > greenhouse["wall_height"]):
            raise ValueError("greenhouse: 棚体或门洞尺寸超出地块")
    if (farm is not None or greenhouse is not None) and (beds is None or "surface" not in config):
        raise ValueError("farm 和 greenhouse 需要 beds 与 surface 配置")


def validate_surface(surface):
    fields = ("cover_material", "alley", "track_strength", "track_half_gauge", "margin")
    require_keys(surface, (*fields, "context"), fields, "surface")
    require_id(surface["cover_material"], "surface.cover_material")
    if surface["alley"] not in ("grass", "bare", "compacted"):
        raise ValueError("surface.alley: 请选择 grass、bare 或 compacted")
    require_number(surface["track_strength"], "surface.track_strength", 0, 1)
    require_number(surface["track_half_gauge"], "surface.track_half_gauge", .05, 2)
    require_number(surface["margin"], "surface.margin", 0, 160)
    if surface.get("context") is not None:
        context = surface["context"]
        fields = ("variant", "row_spacing", "plant_spacing", "road_width", "block_depth")
        require_keys(context, fields, fields, "surface.context")
        require_id(context["variant"], "surface.context.variant")
        for field in fields[1:]:
            require_number(context[field], f"surface.context.{field}", .30, 80)
        if context["road_width"] + context["block_depth"] > surface["margin"]:
            raise ValueError("surface.context: 农路与外围地块超出 surface.margin")


def validate_orchard(config):
    orchard = config["orchard"]
    fields = ("tree_strip_width", "headland_depth", "grass_material", "surroundings_margin",
              "trellis", "irrigation")
    require_keys(orchard, fields, fields, "orchard")
    layout = config["layout"]
    if (layout["type"] != "straight" or layout["row_count"] < 2 or "row_spacing" not in layout
            or layout.get("ridge_width", 0) or config["vegetation"]["crop_type"] != "apple_tree"):
        raise ValueError("orchard: 需要至少两条平地直线苹果树行及 row_spacing")
    require_id(orchard["grass_material"], "orchard.grass_material")
    require_number(orchard["tree_strip_width"], "orchard.tree_strip_width", 0.10, layout["row_spacing"] - 0.10)
    require_number(orchard["headland_depth"], "orchard.headland_depth", 0.50)
    require_number(orchard["surroundings_margin"], "orchard.surroundings_margin", 0, 200)
    for key, fields in (
            ("trellis", ("spacing", "height", "radius", "row_offset", "end_extension")),
            ("irrigation", ("radius", "row_offset"))):
        if orchard[key] is None:
            continue
        trellis_style = ("wire_radius", "post_material") if key == "trellis" else ()
        require_keys(orchard[key], (*fields, *trellis_style), fields, f"orchard.{key}")
        if key == "trellis":
            require_number(orchard[key].get("wire_radius", .010), "orchard.trellis.wire_radius", .001, .02)
            if orchard[key].get("post_material", "wood") not in ("wood", "galvanized"):
                raise ValueError("orchard.trellis.post_material: 请选择 wood 或 galvanized")
        for field in fields:
            limit = None if field == "row_offset" else 2.05 if field == "height" else 0.002
            upper = 0.03 if key == "irrigation" and field == "radius" else None
            value = require_number(orchard[key][field], f"orchard.{key}.{field}", limit, upper)
            if field == "row_offset" and abs(value) >= orchard["tree_strip_width"] / 2:
                raise ValueError(f"orchard.{key}.row_offset: 需要位于树下带内")


def validate_layout(layout):
    if not isinstance(layout, dict) or layout.get("type") not in LAYOUT_DEFAULTS:
        raise ValueError("layout.type: 请选择 straight、arc 或 custom")
    kind = layout["type"]
    if kind == "custom":
        require_keys(layout, ("type", "rows"), ("type", "rows"), "layout")
        require_paths(layout["rows"], "points", "layout.rows")
        return
    required = ("type", "row_count", "origin", "length") if kind == "straight" else (
        "type", "row_count", "center", "radius", "arc_length", "row_spacing")
    require_keys(layout, (*required, *LAYOUT_DEFAULTS[kind], "row_spacing", "aisle_width")
                 if kind == "straight" else (*required, *LAYOUT_DEFAULTS[kind]), required, "layout")
    if type(layout["row_count"]) is not int or layout["row_count"] < 1:
        raise ValueError("layout.row_count: 需要正整数")
    if kind == "straight" and (("row_spacing" in layout) == ("aisle_width" in layout)):
        raise ValueError("layout: row_spacing 与 aisle_width 需要恰好填写一项")
    point = "origin" if kind == "straight" else "center"
    require_point(layout[point], f"layout.{point}")
    for key, value in layout.items():
        if key not in ("type", point, "row_count"):
            minimum = None if key.endswith("_deg") else 0.0 if key.startswith("ridge_") else 0.01
            require_number(value, f"layout.{key}", minimum)
    if bool(layout.get("ridge_width")) != bool(layout.get("ridge_height")):
        raise ValueError("layout: ridge_width 和 ridge_height 需同时启用")
    if kind == "arc" and layout["arc_length"] / layout["radius"] >= 2 * math.pi:
        raise ValueError("layout.arc_length: 内侧行的弧长需小于整圆周长")
