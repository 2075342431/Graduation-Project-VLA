"""决定作业区之外的农业地块和农路边界。"""

import math
import random


def build_surface(config):
    settings = config["surface"]
    context = settings.get("context")
    blocks = []
    if context:
        width, depth = (config["terrain"][key] for key in ("length", "width"))
        road, reach = context["road_width"], context["block_depth"]
        far = road + reach
        parcels = ((-far, depth + road, width + far, depth + far),
                   (-far, -far, width + far, -road),
                   (width + road, -road, width + far, depth + road),
                   (-far, -road, -road, depth + road))
        rng = random.Random(f"{config['seed']}:farm_context")
        row_stride = max(context["row_spacing"], 1.5)
        plant_stride = context["plant_spacing"]
        for index, (x0, y0, x1, y1) in enumerate(parcels, 1):
            inset = min(2.0, (y1 - y0) / 5, (x1 - x0) / 5)
            row_ys = [y0 + inset + n * row_stride
                      for n in range(1 + int((y1 - y0 - 2 * inset) / row_stride))]
            plant_count = max(1, math.floor((x1 - x0 - 2 * inset) / plant_stride) + 1)
            # 给极密的外围种植设置 LOD 间距。可作业地块的种植密度由原布局决定。
            stride = max(1, math.ceil(len(row_ys) * plant_count / 650))
            positions = []
            for y in row_ys:
                for i in range(0, plant_count, stride):
                    x = x0 + inset + i * plant_stride
                    positions.append([x + rng.uniform(-.13, .13), y + rng.uniform(-.11, .11),
                                      rng.uniform(-20, 20), rng.uniform(.88, 1.12)])
            blocks.append({"id": f"parcel_{index:02d}", "bounds": [x0, y0, x1, y1],
                           "row_ys": row_ys, "instances_xy_yaw_scale": positions})
    return {"settings": settings, "context_blocks": blocks, "crop_type": config["vegetation"]["crop_type"]}
