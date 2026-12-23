"""V8 A garage departure, five passages and NorthBarn parking."""

import math
from dataclasses import dataclass

import json
from pathlib import Path

import numpy as np

from scripts.research.v8_topology.planner import Clearance, Edge, select_edges, station
from scripts.research.v8_topology.slow_agent import ExperienceStore

SCENE_ID = "agri_vln_v8_orchard_A_row_guarded_auto_0b5b1154b18b_garage_a032aff826e1_thinrail_6636b8e88662"
INSTRUCTION = "从车库出发，巡完 1 号和 2 号果行，最后到北侧谷仓停稳。"
SPAWN = (-14.25, -24.8, math.pi / 2)
PARK = (-8.95, 23.30, math.pi)
EXIT_Y = -21.35
ORDERS = ("row1_south_northbarn",)
DESTINATION = "/World/Landmarks/NorthBarn"
BLOCKED_WEST_CORRIDOR = (-15.5, -10.5, -12.9, 17.5)


def rounded_path(points, radius=1.50):
    """Replace each corner with its tangent arc, retaining exact end poses."""
    points = np.asarray(points, dtype=float)
    rounded = [points[:1]]
    previous_exit = points[0]
    for a, b, c in zip(points[:-2], points[1:-1], points[2:]):
        vin, vout = b - a, c - b
        u, v = vin / np.linalg.norm(vin), vout / np.linalg.norm(vout)
        turn = math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v))
        if abs(turn) < 1e-6:
            continue
        tangent = radius * math.tan(abs(turn) / 2)
        entry, end = b - u * tangent, b + v * tangent
        if ((entry - previous_exit) @ u < -1e-7 or
                tangent > np.linalg.norm(vout)):
            raise ValueError(f"fillet exceeds connector space at {tuple(b)}")
        center = entry + math.copysign(radius, turn) * np.array([-u[1], u[0]])
        start = math.atan2(*(entry - center)[::-1])
        angular = start + np.linspace(0., turn, max(3, math.ceil(radius * abs(turn) / .04)))
        rounded.append(center + radius * np.column_stack((np.cos(angular), np.sin(angular))))
        previous_exit = end
    rounded.append(points[-1:])
    return np.vstack(rounded)


@dataclass(frozen=True)
class Segment:
    name: str
    start: int
    end: int
    row: int | None = None


class Route:
    def __init__(self, scene, order, colliders, checkpoint=None, transit=3, specification=None):
        if scene["scene_id"] != SCENE_ID:
            raise ValueError("V8 A survey does not apply to this scene")
        self.transit=transit
        self.order = order
        self.rows = {int(task["lane_id"].rsplit("_", 1)[1]): task["centerline"]
                     for task in scene["navigation"]["tasks"]}
        if order != ORDERS[0]:
            raise ValueError("this run fixes row 1 south entry and the NorthBarn destination")
        numbers = list(sorted(self.rows))
        if numbers != [1, 2, 3, 4, 5]:
            raise ValueError("the registered patrol requires the five V8 A passages")
        spec=specification or dict(rows=[1,2],destination="NorthBarn",text=INSTRUCTION)
        self.spec=spec
        self.dest="/World/Landmarks/"+spec["destination"]
        barn=self.dest==DESTINATION
        self.park=PARK if barn else (14.9,-23.45,-math.pi/2)
        numbers=spec["rows"]
        self.numbers = numbers
        self.points, self.segments = [], []
        first_x, first_y = self.rows[numbers[0]][0]
        northbound = True
        entry = [SPAWN[:2], (SPAWN[0], -20.), (first_x, -20.), (first_x, first_y)]
        self.append("garage_to_row", rounded_path(entry))
        for i, number in enumerate(numbers):
            south, north = self.rows[number]
            a, b = (south, north) if northbound else (north, south)
            self.append(f"row_{number}", np.asarray([a, b]), number)
            if i + 1 < len(numbers):
                next_number = numbers[i + 1]
                other = self.rows[next_number][1 if northbound else 0]
                self.append(f"turn_{number}_{next_number}", self.turn_path(b, other, northbound))
            northbound = not northbound
        self.transit=None
        if northbound==barn:
            if transit==numbers[-1]:
                transit=next(i for i in [3,4,2,5,1] if i!=numbers[-1])
            self.transit=transit
            south,north=self.rows[transit]
            self.append("headland_transfer",self.turn_path(b,south if barn else north,not barn))
            self.append(f"row_{transit}_transit",[south,north] if barn else [north,south])
        last_x, last_y = self.points[-1]
        root = Path(__file__).parent
        observed = json.loads((root / "visual.json").read_text())
        if observed["scene_id"] != scene["scene_id"]:
            raise ValueError("visual obstacle audit does not match the scenario")
        clearance = Clearance(colliders, observed["boxes"], BLOCKED_WEST_CORRIDOR)
        merge = (-4.30, PARK[1]) if barn else (14.9,-21.9)
        branches = [
            Edge("north_headland_left", f"row{transit}_n", "barn_approach", "headland_left",
                 rounded_path([(last_x, last_y), (last_x, PARK[1]), merge])),
        ]
        if not barn:
            branches=[Edge("south_to_packing",f"row{transit}_n","barn_approach","transit",
                rounded_path([(last_x,last_y),(last_x,-11.55),(20.8,-11.55),(20.8,-20.3),(14.9,-20.3),merge]))]
        history_state = json.loads((checkpoint or (root / "checkpoint.json")).read_text())
        self.ledger = ExperienceStore(root / (__import__("os").environ["TRIAL"]+".sqlite3"), SCENE_ID, history_state["sha256"])
        self.prior_experience = self.ledger.history()
        penalties = self.ledger.penalties()
        self.alternatives = {}
        costs = {}
        for edge in branches:
            margin, nearest = clearance.nearest(edge.path)
            distance = float(station(edge.path)[-1])
            penalty = penalties.get(edge.name, 0.)
            self.alternatives[edge.name] = {
                "source": edge.source, "target": edge.target, "skill": edge.skill,
                "length_m": distance, "clearance_m": margin, "nearest": nearest,
                "experience_penalty": penalty, "rejection": "geometry_clearance" if margin < .60 else None,
                "xy": edge.path[::5].round(3).tolist() + [edge.path[-1].tolist()],
            }
            if margin >= .60:
                costs[edge.name] = distance + penalty
        self.selected_branch, = select_edges(branches, f"row{transit}_n", "barn_approach", costs)
        selected = next(edge for edge in branches if edge.name == self.selected_branch)
        self.append(selected.name, selected.path)
        self.append("dock_north_barn" if barn else "dock_packing", [merge, self.park[:2]])
        self.clearance = clearance
        self.points = np.asarray(self.points)
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.blockers = [(p, b) for p,b in colliders.items() if self.relevant(p,b)]
        self.check_clearance()
        self.visual_clearance_m, self.visual_nearest = clearance.nearest(self.points)
        if self.visual_clearance_m < .60:
            raise ValueError(f"visual route clearance {self.visual_clearance_m:.2f} m at {self.visual_nearest}")
        if any(self.in_west_corridor(x, y) for x, y in self.points):
            raise ValueError("planned route re-enters the excluded western service corridor")

    @staticmethod
    def in_west_corridor(x, y):
        x0, y0, x1, y1 = BLOCKED_WEST_CORRIDOR
        return x0 <= x <= x1 and y0 <= y <= y1

    @staticmethod
    def relevant(path, bounds):
        return (not path.startswith(("/World/Ground/", "/World/Robot/", "/World/RangerMini/"))
                and bounds[2] < .82 and bounds[5] > .12)

    def append(self, name, points, row=None):
        points = np.asarray(points)
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        t = np.linspace(0, lengths[-1], math.ceil(lengths[-1] / .06) + 1)
        dense = np.column_stack([np.interp(t, lengths, axis) for axis in points.T])
        start = max(0, len(self.points) - 1)
        if self.points and not np.allclose(self.points[-1], dense[0]):
            raise ValueError(f"discontinuous route at {name}")
        self.points.extend(dense[int(bool(self.points)):])
        self.segments.append(Segment(name, start, len(self.points) - 1, row))

    @staticmethod
    def turn_path(a, b, north):
        source, edge = a
        target, _ = b
        side = 1 if north else -1
        y = edge + side * .90
        angle = np.linspace(0., math.pi, 181)
        curve = np.column_stack((source + (target - source) / 2 * (1 - np.cos(angle)),
                                 y + side * min(abs(target - source) / 2, 2.575) * np.sin(angle)))
        return np.vstack((a, curve, b))

    def check_clearance(self):
        gaps = []
        for path, (x0, y0, _, x1, y1, _) in self.blockers:
            dd = np.maximum(np.maximum([x0, y0] - self.points, self.points - [x1, y1]), 0.)
            gaps.append((float(np.linalg.norm(dd, axis=1).min()), path))
        self.min_clearance, self.closest_collider = min(gaps)
        if self.min_clearance < .57:
            raise ValueError(f"{self.order}: only {self.min_clearance:.2f} m to {self.closest_collider}")

    def sample(self, station):
        return tuple(float(np.interp(station, self.arc, axis)) for axis in self.points.T)

    def subgoal(self, station):
        dock_start = self.arc[self.segments[-1].start]
        s = min(station + 2.65, dock_start) if station < dock_start - 1.15 else station + 2.65
        if s >= self.arc[-1]:
            return self.park
        x, y = self.sample(s)
        ahead = self.sample(s + .16)
        return x, y, math.atan2(ahead[1] - y, ahead[0] - x)

    def describe(self):
        return {
            "order": self.order, "rows": self.numbers, "first_entry": [self.numbers[0], "south"],
             "destination_prim": self.dest,
            "route_method": f"garage, rows {self.numbers}, transit {self.transit}, {self.dest}",
            "selected_branch": self.selected_branch, "candidate_branches": self.alternatives,
            "previous_experience": self.prior_experience,
            "visual_clearance_m": self.visual_clearance_m, "visual_nearest": self.visual_nearest,
            "length_m": float(self.arc[-1]),
            "clearance_m": self.min_clearance, "closest_collider": self.closest_collider,
             "segments": [{"name": p.name, "row": p.row, "start_m": float(self.arc[p.start]),
                           "length_m": float(self.arc[p.end] - self.arc[p.start]),
                          "end_m": float(self.arc[p.end])} for p in self.segments],
            "reference_xy": self.points[::5].round(3).tolist() + [list(self.park[:2])],
        }
