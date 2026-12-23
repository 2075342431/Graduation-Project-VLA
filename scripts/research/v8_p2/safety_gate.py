"""Lower-layer protective stop owned by fresh LiDAR, never by the slow VLM.

The upper layer may *advise* that something looks blocked.  That advice is an
audit record only.  This gate is the single place allowed to turn a motion
command into a hold, and it only uses the local scan + its timestamp.
"""
from dataclasses import dataclass
import math

import numpy as np


def scan_stamp(scan):
    """ROS LaserScan header stamp in seconds, or ``None`` if unavailable."""
    try:
        stamp = scan.header.stamp
        value = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        return value if value > 0. else None
    except (AttributeError, TypeError, ValueError):
        return None


@dataclass
class SafetyState:
    hold: bool
    reason: str
    min_range_m: float | None
    age_s: float | None
    samples: int


class SafetyGate:
    """Hysteretic forward-sector guard with a hard stale-scan fail-safe.

    Parameters are deliberately local and physical: ``stop_m`` is the closest
    trusted forward return that still permits motion, ``release_m`` is the
    clearance required before releasing a hold, and ``max_age_s`` rejects a
    scan that is too old to authorize motion.
    """

    def __init__(self, stop_m=.31, release_m=.44, max_age_s=.45,
                 half_width_deg=28., min_range_m=.06, dead_beam_fraction=.02):
        if not (0. < stop_m < release_m):
            raise ValueError("require 0 < stop_m < release_m")
        if max_age_s <= 0.:
            raise ValueError("max_age_s must be positive")
        if not (0. < half_width_deg <= 90.):
            raise ValueError("half_width_deg must be in (0, 90]")
        self.stop_m = float(stop_m)
        self.release_m = float(release_m)
        self.max_age_s = float(max_age_s)
        self.half_width = math.radians(float(half_width_deg))
        self.min_range_m = float(min_range_m)
        if not (0. < dead_beam_fraction <= 1.):
            raise ValueError("dead_beam_fraction must be in (0, 1]")
        self.dead_beam_fraction = float(dead_beam_fraction)
        self._hold = True
        self.state = SafetyState(True, "no_scan", None, None, 0)

    def update(self, scan, now_s):
        """Consume one scan and return the current :class:`SafetyState`.

        A missing, stale or malformed scan holds, and so does a scan whose
        beams have all gone non-finite (dead sensor).  An empty guard cone --
        every beam running past ``range_max`` -- is treated as open space,
        because in ROS a LaserScan reports "no hit within range" as ``inf``.
        Conflating the two is what stalled a protective hold at a headland
        turn where the robot faced 20 m of empty field.
        """
        if scan is None:
            self._set(True, "no_scan", None, None, 0)
            return self.state
        stamp = scan_stamp(scan)
        age = None if stamp is None else max(0., float(now_s) - stamp)
        if age is None:
            self._set(True, "scan_without_stamp", None, None, 0)
            return self.state
        if age > self.max_age_s:
            self._set(True, "stale_scan", None, age, 0)
            return self.state
        try:
            ranges = np.asarray(scan.ranges, dtype=float)
            angles = float(scan.angle_min) + np.arange(len(ranges), dtype=float) * float(scan.angle_increment)
        except (AttributeError, TypeError, ValueError):
            self._set(True, "malformed_scan", None, age, 0)
            return self.state
        bearing = np.abs((angles + math.pi) % (2. * math.pi) - math.pi)
        sector = ranges[bearing <= self.half_width]
        if sector.size == 0:
            # The scan carries no beam inside the guard cone: wrong frame or
            # truncated message, so there is nothing to trust.
            self._set(True, "blind_front_sector", None, age, 0)
            return self.state
        finite = np.isfinite(ranges)
        if np.count_nonzero(finite) < self.dead_beam_fraction * ranges.size:
            self._set(True, "sensor_dead", None, age, 0)
            return self.state
        valid = sector[np.isfinite(sector) & (sector >= self.min_range_m)]
        if not len(valid) and not np.all(np.isposinf(sector)):
            self._set(True, "invalid_front", None, age, 0)
            return self.state
        if not len(valid):
            # Every beam in the cone ran past ``range_max``: open space, not
            # blindness.  ``inf`` is a measurement of "nothing within range",
            # so it releases instead of stalling the vehicle in an empty yard.
            self._set(False, "no_return_in_range", None, age, 0)
            return self.state
        nearest = float(np.min(valid))
        if self._hold:
            hold = nearest < self.release_m
            reason = "clearance_below_release" if hold else "released"
        else:
            hold = nearest < self.stop_m
            reason = "clearance_below_stop" if hold else "clear"
        self._set(hold, reason, nearest, age, int(len(valid)))
        return self.state

    def _set(self, hold, reason, nearest, age, samples):
        self._hold = bool(hold)
        self.state = SafetyState(self._hold, str(reason), nearest, age, samples)

    @property
    def hold(self):
        return self._hold

    def filter(self, twist):
        """Return ``twist`` only when the gate releases; otherwise zero it."""
        if not self._hold:
            return twist
        try:
            twist.linear.x = 0.
            twist.linear.y = 0.
            twist.linear.z = 0.
            twist.angular.x = 0.
            twist.angular.y = 0.
            twist.angular.z = 0.
            return twist
        except AttributeError:
            return None
