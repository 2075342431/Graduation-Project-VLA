import copy
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from agri_scene_generator.config import ROOT, read_yaml, resolve_config
from agri_scene_generator.exporters.navigation import rasterize
from agri_scene_generator.generate_scene import main as generate
from agri_scene_generator.generators.geometry import RowPath
from agri_scene_generator.generators.layout import build_scene
from agri_scene_generator.registry import select_assets
from agri_scene_generator.validation import inspect_scene


def scene(template=None, user=None, seed=None):
    config = resolve_config(template, user, seed)
    return build_scene(config, select_assets(config, ROOT / "assets/registry.yaml"))


class LayoutTests(unittest.TestCase):
    def test_seed_and_paired_lighting(self):
        first = scene("apple_orchard")
        self.assertEqual(first, scene("apple_orchard", seed=42))
        self.assertNotEqual(first["plant_instances"], scene("apple_orchard", seed=43)["plant_instances"])
        overcast = scene("apple_orchard", {"lighting": {"preset": "overcast"}})
        self.assertEqual(first["base_layout_id"], overcast["base_layout_id"])
        self.assertNotEqual(first["scene_id"], overcast["scene_id"])
        self.assertEqual(first["navigation"], overcast["navigation"])
        self.assertEqual(len(first["plant_instances"]), 32)
        self.assertFalse(inspect_scene(first))

    def test_arclength_sampling(self):
        polyline = RowPath("bent", ((0, 0), (3, 0), (3, 4)))
        self.assertEqual(polyline.pose(4), ((3, 1), (0, 1)))
        curved = scene("curved_crop_rows", {"vegetation": {"position_jitter": 0}})
        first, second = curved["plant_instances"][:2]
        p, q = first["position"], second["position"]
        angle = math.atan2(q[1] - 11.5, q[0] - 3) - math.atan2(p[1] - 11.5, p[0] - 3)
        self.assertAlmostEqual(angle * 10, 0.7)
        self.assertFalse(inspect_scene(curved))

    def test_invalid_geometry_has_object_ids(self):
        with self.assertRaisesRegex(ValueError, "row_01"):
            scene("apple_orchard", {"vegetation": {"plants_per_row": 99}})
        with self.assertRaisesRegex(ValueError, "missing"):
            scene("apple_orchard", {"vegetation": {"variants": ["missing"]}})
        invalid = scene("apple_orchard", {"layout": {"row_spacing": 3.5}})
        self.assertTrue(any(issue["message"].startswith("zone_lane_01") for issue in inspect_scene(invalid)))
        custom = read_yaml(ROOT / "configs/custom_example.yaml")
        custom.pop("navigation")
        custom["layout"]["rows"][1]["points"] = [[3, 3], [3, 9], [33, 10]]
        issues = inspect_scene(scene(user=custom))
        self.assertTrue(any("row_01 与 row_02" in issue["message"] for issue in issues))
        self.assertTrue(any("row_02: 作物行超出地面" in issue["message"] for issue in issues))

    def test_tasks_use_direction_and_renumber_after_missing_plants(self):
        orchard = scene("apple_orchard", {"vegetation": {"missing_rate": 0.25}})
        nav = orchard["navigation"]
        left = [zone for zone in nav["parking_zones"]
                if zone["lane_id"] == "lane_01" and zone["side"] == "left"]
        right = [zone for zone in nav["parking_zones"]
                 if zone["lane_id"] == "lane_01" and zone["side"] == "right"]
        self.assertEqual([z["ordinal"] for z in left], list(range(1, len(left) + 1)))
        self.assertTrue(all(z["plant_id"].startswith("row_02") for z in left))
        self.assertTrue(all(z["plant_id"].startswith("row_01") for z in right))
        stop_tasks = {task["parking_zone_id"]: task for task in nav["tasks"] if "parking_zone_id" in task}
        self.assertEqual(stop_tasks[left[0]["id"]]["spawn"], stop_tasks[right[0]["id"]]["spawn"])
        self.assertNotEqual(stop_tasks[left[0]["id"]]["goal"], stop_tasks[right[0]["id"]]["goal"])

    def test_map_uses_actual_colliders(self):
        field = scene("cabbage_field")
        pgm, config = rasterize(field)
        _, size, _, pixels = pgm.split(b"\n", 3)
        cols, rows = map(int, size.split())
        res = config["resolution"]

        def pixel(x, y):
            return pixels[(rows - 1 - int(y / res)) * cols + int(x / res)]

        for obstacle in field["obstacles"]:
            self.assertEqual(pixel(*obstacle["center"][:2]), 0)
        lane = field["navigation"]["lanes"][0]
        self.assertEqual(pixel(*lane["entry"][:2]), 254)

    def test_visual_assets_change_bounds_and_keep_navigation_geometry(self):
        for template, variants in (("apple_orchard", ["apple_round", "apple_upright"]),
                                   ("cabbage_field", ["cabbage_green"])):
            with self.subTest(template=template):
                config = resolve_config(template, {"vegetation": {"variants": variants}})
                debug = build_scene(config, select_assets(config, ROOT / "assets/registry.yaml"))
                visual = build_scene(config, select_assets(config, ROOT / "assets/registry_visual.yaml"))
                self.assertEqual(debug["base_layout_id"], visual["base_layout_id"])
                self.assertEqual(debug["obstacles"], visual["obstacles"])
                self.assertEqual(debug["navigation"], visual["navigation"])
                self.assertEqual(rasterize(debug), rasterize(visual))
                self.assertNotEqual(debug["plant_instances"], visual["plant_instances"])
                self.assertTrue(all("usd" in plant for plant in visual["assets"]["plants"].values()))

    def test_ridge_endpoints_are_valid_when_spacing_divides_length(self):
        for seed in (0, 1, 2, 42):
            with self.subTest(seed=seed):
                field = scene("cabbage_field", {"layout": {"length": 14.4, "row_count": 4}}, seed=seed)
                self.assertFalse([issue for issue in inspect_scene(field) if issue["severity"] == "error"])
        rotated = scene("cabbage_field", {"terrain": {"length": 32, "width": 30},
                                         "layout": {"length": 14.4, "row_count": 4,
                                                    "heading_deg": 31, "origin": [6, 5]}}, seed=7)
        self.assertFalse([issue for issue in inspect_scene(rotated) if issue["severity"] == "error"])

    def test_modern_orchard_surface_facilities_and_headland(self):
        config = resolve_config("modern_orchard")
        orchard = build_scene(config, select_assets(config, ROOT / "assets/registry_visual.yaml"))
        self.assertFalse(inspect_scene(orchard))
        self.assertEqual(len(orchard["plant_instances"]), 60)
        environment = orchard["environment"]
        self.assertEqual(len(environment["grass_alleys"]), 3)
        self.assertEqual(len(environment["headlands"]), 2)
        self.assertEqual(len(environment["structures"]), 16)
        poles = [obstacle for obstacle in orchard["obstacles"] if obstacle.get("kind") == "trellis_post"]
        self.assertEqual(len(poles), 20)
        pgm, settings = rasterize(orchard)
        _, size, _, pixels = pgm.split(b"\n", 3)
        width, height = map(int, size.split())
        resolution = settings["resolution"]
        for post in poles:
            x, y, _ = post["center"]
            self.assertEqual(pixels[(height - 1 - int(y / resolution)) * width + int(x / resolution)], 0)
        links = orchard["navigation"]["headland_connections"]
        self.assertEqual(len(links), 2)
        self.assertEqual(links[0]["from_lane"], "lane_01")
        self.assertEqual(links[0]["to_lane"], "lane_02")
        self.assertGreater(max(x for x, _ in links[0]["centerline"]), 28)
        self.assertAlmostEqual(links[0]["turn_radius"], 2.25)

    def test_modern_orchard_rejects_insufficient_headland_depth(self):
        config = resolve_config("modern_orchard", {"orchard": {"headland_depth": 3}})
        orchard = build_scene(config, select_assets(config, ROOT / "assets/registry_visual.yaml"))
        self.assertTrue(any("超出声明的地头深度" in row["message"] for row in inspect_scene(orchard)))

    def test_refined_orchard_visual_context_preserves_baseline_navigation(self):
        old = scene("modern_orchard")
        refined = scene("modern_orchard_refined")
        self.assertEqual(old["obstacles"], refined["obstacles"])
        self.assertEqual(old["navigation"], refined["navigation"])
        self.assertEqual(old["base_layout_id"], refined["base_layout_id"])
        self.assertEqual(len(refined["surface"]["context_blocks"]), 4)
        self.assertFalse(inspect_scene(refined))
        alternative = scene("modern_orchard_refined", {
            "surface": {"alley": "bare", "track_strength": 0, "context": None},
            "orchard": {"trellis": None, "irrigation": None},
            "navigation": None,
        }, seed=23)
        self.assertFalse(inspect_scene(alternative))
        self.assertEqual(len(alternative["environment"]["structures"]), 0)
        self.assertFalse(alternative["surface"]["context_blocks"])

    def test_custom_smart_farm_uses_collision_mesh_footprint_and_flat_planting_top(self):
        custom = {"type": "custom", "rows": [
            {"id": "ridge_a", "points": [[8, 6], [16, 7], [25, 9]]},
            {"id": "ridge_b", "points": [[8, 9], [16, 10], [25, 12]]},
        ]}
        override = {"layout": custom, "navigation": {"mode": "manual", "lanes": [
            {"id": "service", "centerline": [[8, 7.5], [16, 8.5], [25, 10.5]]},
        ]}}
        farm = scene("smart_farm", override)
        self.assertFalse(inspect_scene(farm))
        self.assertTrue(all(p["position"][2] == .23 for p in farm["plant_instances"]))
        pgm, settings = rasterize(farm)
        _, size, _, pixels = pgm.split(b"\n", 3)
        cols, rows = map(int, size.split())
        res = settings["resolution"]
        self.assertEqual(pixels[(rows - 1 - int(7 / res)) * cols + int(16 / res)], 0)
        self.assertEqual(pixels[(rows - 1 - int(8.5 / res)) * cols + int(16 / res)], 254)

    def test_greenhouse_transit_with_open_and_too_narrow_doors(self):
        greenhouse = scene("harvest_greenhouse")
        self.assertFalse(inspect_scene(greenhouse))
        self.assertEqual(len(greenhouse["navigation"]["entrances"]), 1)
        self.assertEqual(len([o for o in greenhouse["obstacles"] if o.get("kind") == "greenhouse_wall"]), 6)
        narrow = scene("harvest_greenhouse", {
            "greenhouse": {"door_width": 1.10},
            "navigation": {"vehicle_radius": .48, "safety_margin": .12},
        })
        self.assertTrue(any(issue["message"].startswith("greenhouse_central_aisle")
                            for issue in inspect_scene(narrow)))

    def test_relocatable_export_without_navigation(self):
        try:
            from pxr import Usd  # noqa: F401
        except ImportError:
            self.skipTest("需要 OpenUSD")
        from agri_scene_generator.validate_scene import validate

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "farm.yaml"
            original = root / "original"
            moved = root / "relocated"
            config.write_text("template: apple_orchard\nnavigation: null\n")
            self.assertEqual(generate(["--config", str(config), "--out", str(original)]), 0)
            shutil.move(original, moved)
            data = validate(moved)
            self.assertNotIn("navigation", data)
            self.assertFalse((moved / "map.yaml").exists())
            self.assertFalse((moved / "tasks.json").exists())
            damaged = copy.deepcopy(data)
            damaged["plant_instances"][0]["position"][0] += 1
            (moved / "metadata.json").write_text(json.dumps(damaged))
            with self.assertRaisesRegex(ValueError, "metadata.json"):
                validate(moved)
