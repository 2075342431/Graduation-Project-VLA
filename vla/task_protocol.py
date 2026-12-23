"""Shared semantics for the versioned refined-orchard tasks."""

import math

REFINED_V2 = "refined_orchard_v2"
LAST_ODOM_GAP = 0.25


class ParkingHold:
    """Report both the first qualifying sample and the current continuous hold."""

    def __init__(self, center, yaw, radius, heading_limit, speed_limit, yaw_rate_limit, hold):
        self.center = center
        self.yaw = yaw
        self.radius = radius
        self.heading_limit = heading_limit
        self.speed_limit = speed_limit
        self.yaw_rate_limit = yaw_rate_limit
        self.hold = hold
        self.previous = None
        self.start = None
        self.duration = 0.0
        self.first_success = None

    def update(self, odom):
        stamp, x, y, yaw, speed, yaw_rate = odom
        if self.previous is not None:
            gap = stamp - self.previous[0]
            if gap == 0:
                return
            if not 0 < gap <= LAST_ODOM_GAP:
                self.start = None
                self.duration = 0.0
            else:
                speed = max(abs(speed), math.hypot(x - self.previous[1], y - self.previous[2]) / gap)
        self.previous = odom
        inside = (math.hypot(x - self.center[0], y - self.center[1]) <= self.radius
                  and (self.yaw is None or abs(math.remainder(yaw - self.yaw, math.tau)) <= self.heading_limit)
                  and abs(speed) <= self.speed_limit and abs(yaw_rate) <= self.yaw_rate_limit)
        if not inside:
            self.start = None
            self.duration = 0.0
            return
        if self.start is None:
            self.start = stamp
        self.duration = stamp - self.start
        if self.duration >= self.hold and self.first_success is None:
            self.first_success = stamp


class BranchProgress:
    """Measure traversal of a directed refined-orchard headland connection."""

    def __init__(self, entry_xy, center_band, yaw):
        self.x, self.y = entry_xy
        self.band = center_band
        self.yaw = yaw
        self.crossed_headland = False
        self.progress = 0.0

    def update(self, odom):
        _, x, y, yaw, _, _ = odom
        self.crossed_headland |= x > self.x
        if (self.crossed_headland and abs(y - self.y) <= self.band
                and abs(math.remainder(yaw - self.yaw, math.tau)) <= math.pi / 2):
            self.progress = max(self.progress, self.x - x)


def continuing_labels(frame_time, future_times, end, route_valid):
    """Mask the recording teardown and every unsupported future waypoint."""
    return frame_time < end, (future_times < end) & route_valid
