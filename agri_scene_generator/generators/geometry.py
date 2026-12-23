"""米制二维路径与障碍几何。"""

import bisect
import math
from dataclasses import dataclass
from functools import cached_property


def vector(a, b):
    return b[0] - a[0], b[1] - a[1]


def offset(point, tangent, forward=0.0, left=0.0):
    x, y = tangent
    return point[0] + forward * x - left * y, point[1] + forward * y + left * x


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def project(point, a, b):
    dx, dy = vector(a, b)
    x, y = vector(a, point)
    squared_length = dx * dx + dy * dy
    ratio = max(0.0, min(1.0, (x * dx + y * dy) / squared_length)) if squared_length else 0.0
    return (a[0] + ratio * dx, a[1] + ratio * dy), ratio


@dataclass(frozen=True)
class RowPath:
    id: str
    points: tuple
    arc: tuple | None = None  # center, radius, start angle, total angle

    def __post_init__(self):
        if any(math.dist(a, b) < 1e-8 for a, b in self.segments):
            raise ValueError(f"{self.id}: 相邻坐标点重合")

    @classmethod
    def circle(cls, ident, center, radius, start, angle):
        steps = max(2, math.ceil(max(radius * angle / 0.20, angle / 0.04)))
        arc = center, radius, start, angle
        points = tuple(cls.arc_pose(arc, radius * angle * k / steps)[0] for k in range(steps + 1))
        return cls(ident, points, arc)

    @staticmethod
    def arc_pose(arc, distance):
        center, radius, start, _ = arc
        angle = start + distance / radius
        c, s = math.cos(angle), math.sin(angle)
        return (center[0] + radius * c, center[1] + radius * s), (-s, c)

    @cached_property
    def segments(self):
        return tuple(zip(self.points, self.points[1:]))

    @cached_property
    def lengths(self):
        lengths = [0.0]
        for a, b in self.segments:
            lengths.append(lengths[-1] + math.dist(a, b))
        return lengths

    @property
    def length(self):
        return self.arc[1] * self.arc[3] if self.arc else self.lengths[-1]

    def pose(self, distance):
        distance = min(max(distance, 0.0), self.length)
        if self.arc:
            return self.arc_pose(self.arc, distance)
        i = min(bisect.bisect_right(self.lengths, distance) - 1, len(self.segments) - 1)
        a, b = self.segments[i]
        dx, dy = vector(a, b)
        length = self.lengths[i + 1] - self.lengths[i]
        tangent = dx / length, dy / length
        return offset(a, tangent, distance - self.lengths[i]), tangent

    def locate(self, point):
        best = (math.inf, 0.0, 0.0)
        for i, (a, b) in enumerate(self.segments):
            p, t = project(point, a, b)
            d = math.dist(point, p)
            if d < best[0]:
                length = self.lengths[i + 1] - self.lengths[i]
                best = d, self.lengths[i] + t * length, cross(vector(a, b), vector(p, point)) / length
        # 将弦长投影换到真实弧长坐标。
        return best[0], best[1] * self.length / self.lengths[-1], best[2]


def segment_distance(a, b, c, d):
    ab, cd = vector(a, b), vector(c, d)
    det = cross(ab, cd)
    if abs(det) > 1e-12:
        ac = vector(a, c)
        t, u = cross(ac, cd) / det, cross(ac, ab) / det
        if 0 <= t <= 1 and 0 <= u <= 1:
            return 0.0
    return min(math.dist(p, project(p, x, y)[0])
               for p, x, y in ((a, c, d), (b, c, d), (c, a, b), (d, a, b)))


def box_points(obstacle):
    yaw = obstacle["yaw"]
    tangent = math.cos(yaw), math.sin(yaw)
    x, y = (n / 2.0 for n in obstacle["size"][:2])
    return [offset(obstacle["center"], tangent, a, b)
            for a, b in ((-x, -y), (x, -y), (x, y), (-x, y))]


def point_in_box(point, obstacle, pad=0.0):
    c, s = math.cos(obstacle["yaw"]), math.sin(obstacle["yaw"])
    x, y = vector(obstacle["center"], point)
    length, width = obstacle["size"][:2]
    # 旋转到垄的局部坐标时，恰在端点的植株可能有浮点舍入误差。
    tolerance = pad + 1e-9
    return (abs(x * c + y * s) <= length / 2 + tolerance
            and abs(-x * s + y * c) <= width / 2 + tolerance)


def bed_footprint(bed, top=False):
    sections = bed["sections"]
    if top:
        r = (1 - bed["top_fraction"]) / 2
        sections = [[(a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r),
                     (b[0] + (a[0] - b[0]) * r, b[1] + (a[1] - b[1]) * r)] for a, b in sections]
    return [tuple(a) for a, _ in sections] + [tuple(b) for _, b in reversed(sections)]


def polygon_edges(polygon):
    return zip(polygon, polygon[1:] + polygon[:1])


def point_in_polygon(point, polygon):
    x, y = point[:2]
    inside = False
    for a, b in polygon_edges(polygon):
        if min(a[0], b[0]) - 1e-8 <= x <= max(a[0], b[0]) + 1e-8 and (
                min(a[1], b[1]) - 1e-8 <= y <= max(a[1], b[1]) + 1e-8):
            if abs(cross(vector(a, b), (x - a[0], y - a[1]))) < 1e-8:
                return True
        if (a[1] > y) != (b[1] > y) and x < a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]):
            inside = not inside
    return inside


def obstacle_distance(a, b, obstacle, clearance=False):
    if obstacle["shape"] == "cylinder":
        center = obstacle["center"][:2]
        radius = obstacle["clearance_radius"] if clearance else obstacle["radius"]
        return math.dist(center, project(center, a, b)[0]) - radius
    if obstacle["shape"] == "bed":
        corners = bed_footprint(obstacle)
        contained = point_in_polygon(a, corners) or point_in_polygon(b, corners)
    else:
        corners = box_points(obstacle)
        contained = point_in_box(a, obstacle) or point_in_box(b, obstacle)
    if contained:
        return 0.0
    return min(segment_distance(a, b, p, q) for p, q in polygon_edges(corners))


def inside(point, terrain, pad=0.0):
    return pad - 1e-8 <= point[0] <= terrain["length"] - pad + 1e-8 and (
        pad - 1e-8 <= point[1] <= terrain["width"] - pad + 1e-8)
