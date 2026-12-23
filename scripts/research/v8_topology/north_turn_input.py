"""Input adapter for the existing VLA waypoint trace and full-circle LaserScan."""
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from scripts.research.v8_topology.north_turn import Forecast, Pose


class PolicyTrace:
    """Match the planner's scored waypoint packet to the policy's Twist."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.offset = 0
        self.forecast = None
        self.twist = None

    def read(self, wall_s: float, pending_twist) -> Optional[Forecast]:
        if not self.path.is_file():
            return None
        with self.path.open("rb") as source:
            source.seek(self.offset)
            while True:
                line = source.readline()
                if not line.endswith(b"\n"):
                    break
                self.offset = source.tell()
                self.forecast, self.twist = self._decode(line, wall_s)
        if (self.forecast is None or pending_twist is None or len(pending_twist) != 2
                or not np.isfinite(pending_twist).all()):
            return None
        if any(abs(a - b) > .015 for a,b in zip(self.twist, pending_twist)):
            return None
        return self.forecast

    @staticmethod
    def _decode(line, wall_s):
        try:
            packet = json.loads(line)
            pose = tuple(packet["pose"])
            goal = tuple(packet["goal"])
            twist = tuple(packet["proposal"])
            selected = packet["selected"]
            sim_s = float(packet["sim_s"])
            if len(pose) != 3 or len(goal) != 3 or len(twist) != 2 or selected is None:
                return None, None
            if (not isinstance(selected, int) or selected < 0
                    or not np.isfinite((sim_s, *pose, *goal, *twist)).all()):
                return None, None
            waypoints = np.asarray(packet["candidates"][selected], dtype=float)
            if waypoints.ndim != 2 or waypoints.shape[1] != 2 or not np.isfinite(waypoints).all():
                return None, None
        except (ValueError, TypeError, KeyError, IndexError):
            return None, None
        return Forecast(sim_s, wall_s, pose, goal, waypoints, True), twist


def laser_clearance(scan, pose: Pose, now_sim_s: float, offset_xy):
    """Return a clearance query only when the current scan covers the vehicle sides."""
    if scan is None or not np.isfinite((now_sim_s,*pose,*offset_xy)).all():
        return None
    header = scan.header.stamp
    dt = now_sim_s - (header.sec + header.nanosec * 1e-9)
    ranges = np.asarray(scan.ranges, dtype=float)
    if (not 0. <= dt <= .22 or len(ranges) < 180
            or abs(len(ranges) * scan.angle_increment - math.tau) > .12):
        return None
    finite = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    seen = finite | np.isposinf(ranges)
    if not np.all(seen):
        return None
    angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
    front = np.abs(np.arctan2(np.sin(angles), np.cos(angles))) <= math.radians(20)
    if np.any(front & finite & (ranges < .50)):
        return None
    detected = np.column_stack((ranges[finite] * np.cos(angles[finite]),
                                ranges[finite] * np.sin(angles[finite]))) + offset_xy
    x,y,yaw = pose
    c,s = math.cos(yaw),math.sin(yaw)
    world = detected @ np.array([[c,s],[-s,c]]) + (x,y)
    def nearest(points):
        if not len(world):
            return float(scan.range_max)
        return float(np.linalg.norm(points[:, None, :] - world, axis=2).min())
    return nearest
