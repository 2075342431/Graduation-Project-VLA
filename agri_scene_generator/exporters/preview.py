"""从最终布局绘制离线俯视图。"""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle

from ..generators.geometry import bed_footprint, box_points


def write_preview(scene, issues, path):
    fig = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    terrain = scene["terrain"]
    ax.add_patch(Rectangle((0, 0), terrain["length"], terrain["width"],
                           facecolor="#e8d6be", edgecolor="#8b6650"))
    environment = scene.get("environment")
    if environment:
        for key, color in (("grass_alleys", "#d5dfb6"), ("tree_strips", "#c69c78"),
                           ("headlands", "#d7c0a0")):
            for polygon in environment[key]:
                ax.add_patch(Polygon(polygon, facecolor=color, edgecolor="none"))
        for line in environment["structures"]:
            if line["kind"] == "drip_line":
                ax.plot(*zip(*(p[:2] for p in line["points"])), color="#655749", linestyle=":", lw=0.6)
    agriculture = scene.get("agriculture", {})
    for area in agriculture.get("service_areas", []):
        x0, y0, x1, y1 = area["bounds"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#c8b290", edgecolor="none"))
    for obstacle in scene["obstacles"]:
        if obstacle["shape"] == "box":
            ax.add_patch(Polygon(box_points(obstacle), color="#c19470"))
        if obstacle["shape"] == "bed":
            ax.add_patch(Polygon(bed_footprint(obstacle), color="#b89474"))
            ax.add_patch(Polygon(bed_footprint(obstacle, top=True), color="#cfaa89"))
    for row in scene["crop_rows"]:
        ax.plot(*zip(*row["points"]), color="#896549", linewidth=0.85, linestyle=":")
        ax.annotate(row["id"], row["points"][0], xytext=(-6, 4), textcoords="offset points",
                    ha="right", fontsize=7)
    for plant in scene["plant_instances"]:
        color = scene["assets"]["plants"][plant["variant_id"]]["color"]
        ax.add_patch(Circle(plant["position"][:2], plant["visual_radius"],
                            facecolor=color, edgecolor="none", alpha=0.65))
    for obstacle in scene["obstacles"]:
        if obstacle["shape"] == "cylinder":
            ax.add_patch(Circle(obstacle["center"][:2], obstacle["radius"],
                                facecolor="#402a20", edgecolor="none"))
        if obstacle.get("kind") == "trellis_post":
            ax.scatter(*obstacle["center"][:2], marker="s", c="#342829", s=8, zorder=4)
    nav = scene.get("navigation", {})
    for lane in nav.get("lanes", []):
        ax.plot(*zip(*lane["centerline"]), color="#12639b", linewidth=1.3, linestyle="--")
        x, y, _ = lane["entry"]
        ax.annotate(lane["id"], (x, y), xytext=(-6, 4), textcoords="offset points",
                    ha="right", fontsize=7, color="#12639b")
        ax.annotate("", xy=lane["centerline"][-1], xytext=lane["centerline"][-2],
                    arrowprops={"arrowstyle": "->", "color": "#12639b"})
    for zone in nav.get("parking_zones", []):
        ax.add_patch(Circle(zone["center"], zone["radius"], fill=False, edgecolor="#8244ab", lw=0.9))
    for link in nav.get("headland_connections", []):
        ax.plot(*zip(*link["centerline"]), color="#247557", lw=1.0, linestyle="-.")
    for entrance in nav.get("entrances", []):
        ax.plot(*zip(*entrance["centerline"]), color="#247557", lw=1.3, linestyle="-.")
    errors = [(p, issue["severity"]) for issue in issues for p in issue["points"]]
    if errors:
        ax.scatter(*zip(*(p for p, _ in errors)), marker="x", s=42, zorder=10,
                   c=["#c71e23" if severity == "error" else "#e59113" for _, severity in errors])
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set(xlabel="X (m)", ylabel="Y (m)",
           title=f"{scene['scene_type']}  |  seed {scene['seed']}  |  {len(scene['plant_instances'])} plants")
    fig.savefig(path, dpi=130)
