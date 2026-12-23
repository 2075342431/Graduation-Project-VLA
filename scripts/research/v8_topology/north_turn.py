"""Guard VLA predictions and select verified forward goals on a surveyed turn.

The caller checks message freshness and current contact telemetry, holds the
vehicle when permission is denied, and lets VLA generate all driving commands.
"""
from dataclasses import dataclass
import math
from typing import Callable, Optional, Tuple

import numpy as np


Pose = Tuple[float, float, float]
Clearance = Callable[[np.ndarray], float]


@dataclass(frozen=True)
class PredictionCheck:
    allowed: bool
    reason: str
    max_deviation_m: float
    min_clearance_m: float


@dataclass(frozen=True)
class ForwardGoal:
    pose: Pose
    station_m: float
    deviation_m: float
    min_clearance_m: float


class NorthTurn:
    """The audited turn geometry, normal corridor, and stopped rejoin envelope."""

    def __init__(self, points, clearance: Clearance):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("a finite, ordered XY turn polyline is required")
        start = points[:-1]
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        if np.any(lengths <= 1e-6):
            raise ValueError("duplicate turn point")
        self.points = points
        self.start = start
        self.delta = delta
        self.lengths = lengths
        self.s = np.r_[0.0, np.cumsum(lengths)]
        self.clearance = clearance
        self.corridor_m = .82
        self.rejoin_limit_m = .94
        self.min_clearance_m = .60

    def locate(self, points):
        xy = np.atleast_2d(points)
        displacement = xy[:, None, :] - self.start
        fraction = np.clip(np.einsum("ijk,jk->ij", displacement, self.delta) /
                           self.lengths**2, 0., 1.)
        distances = np.linalg.norm(displacement - fraction[:, :, None] * self.delta, axis=2)
        index = np.argmin(distances, axis=1)
        row = np.arange(len(xy))
        return self.s[index] + fraction[row, index] * self.lengths[index], distances[row, index]

    def sample(self, station):
        point = [float(np.interp(station, self.s, self.points[:, j])) for j in range(2)]
        idx = int(np.clip(np.searchsorted(self.s, station, side="right") - 1, 0, len(self.delta) - 1))
        dx, dy = self.delta[idx]
        return (*point, math.atan2(dy, dx))

    @staticmethod
    def _sample_connector(start, end):
        count = 1 + max(1, math.ceil(np.linalg.norm(end-start) / .06))
        return np.linspace(start, end, count)

    def _permitted(self, deviations, rejoin):
        maximum = float(np.max(deviations))
        if maximum <= self.corridor_m:
            return True
        # A stationary, already off-track start may move only back toward the corridor.
        if not rejoin or not self.corridor_m < deviations[0] <= self.rejoin_limit_m:
            return False
        inside = np.flatnonzero(deviations <= self.corridor_m)
        if not len(inside):
            return False
        prefix = deviations[:inside[0]]
        return (np.all(np.diff(prefix) <= .022) and maximum <= deviations[0] + .022
                and np.all(deviations[inside[0]:] <= self.corridor_m))

    def check(self, pose: Pose, local_waypoints, *, rejoin=False,
              live_clearance: Optional[Clearance] = None):
        """Check the predicted center sweep against the surveyed corridor and occupancy."""
        local = np.asarray(local_waypoints, dtype=float)
        if local.ndim != 2 or local.shape[1] != 2 or not len(local) or not np.isfinite(local).all():
            return PredictionCheck(False, "missing_prediction", math.inf, 0.)
        if not np.isfinite(pose).all():
            return PredictionCheck(False, "missing_pose", math.inf, 0.)
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        world = local @ np.array([[c, s], [-s, c]]) + (x, y)
        forecast = np.vstack(([x, y], world))
        distances = np.linalg.norm(np.diff(forecast, axis=0), axis=1)
        if float(np.max(distances)) > .65:
            return PredictionCheck(False, "discontinuous_prediction", math.inf, 0.)
        sweep = np.vstack([self._sample_connector(a, b) for a, b in zip(forecast, forecast[1:])])
        _, deviations = self.locate(sweep)
        farthest = float(np.max(deviations))
        if not self._permitted(deviations, rejoin):
            return PredictionCheck(False, "predicted_corridor_exit", farthest, 0.)
        margin = self.clearance(sweep)
        if live_clearance is not None:
            margin = min(margin, live_clearance(sweep))
        allowed = math.isfinite(margin) and margin >= self.min_clearance_m
        return PredictionCheck(allowed, "clear" if allowed else "predicted_obstacle", farthest, margin)

    def forward_goal(self, pose: Pose, *, rejoin=False, stopped_s=0.,
                     live_clearance: Optional[Clearance] = None, attempted=()):
        """Select the next short forward goal. Rejoin requires fresh local evidence."""
        if not np.isfinite(pose).all():
            return None
        if rejoin and (not math.isfinite(stopped_s) or stopped_s < .55 or live_clearance is None):
            return None
        start = np.asarray(pose[:2], dtype=float)
        (station,), (deviation,) = self.locate(start)
        last_station = self.s[-1]
        tried = np.asarray(attempted, dtype=float)
        for preview in (1.25, .90, 1.65, .70):
            target = min(station + preview, last_station)
            if target - station < .30 or np.any(np.abs(tried - target) < .13):
                continue
            goal = self.sample(target)
            end = np.asarray(goal[:2])
            bearing = math.atan2(end[1] - start[1], end[0] - start[0])
            if abs(math.remainder(pose[2] - bearing, math.tau)) > math.radians(65):
                continue
            sweep = self._sample_connector(start, end)
            _, gaps = self.locate(sweep)
            if not self._permitted(gaps, rejoin):
                continue
            margin = self.clearance(sweep)
            if live_clearance is not None:
                margin = min(margin, live_clearance(sweep))
            if math.isfinite(margin) and margin >= self.min_clearance_m:
                return ForwardGoal(goal, float(target), float(deviation), margin)
        return None


@dataclass(frozen=True)
class Forecast:
    sim_s: float
    received_wall_s: float
    pose: Pose
    goal: Pose
    local_waypoints: np.ndarray
    selected: bool


class TurnInterlock:
    """Allow only a verified, fresh prediction for the currently issued goal."""

    def __init__(self, turn: NorthTurn):
        self.turn = turn
        self.goal = None
        self.issued_sim_s = math.inf
        self.rejoin = False

    def issue(self, goal: Pose, sim_s: float, *, rejoin=False):
        if not np.isfinite((*goal, sim_s)).all():
            raise ValueError("non-finite goal or command time")
        self.goal = goal
        self.issued_sim_s = sim_s
        self.rejoin = rejoin

    def hold(self):
        self.goal = None
        self.issued_sim_s = math.inf
        self.rejoin = False

    def authorize(self, forecast: Optional[Forecast], sim_s: float, wall_s: float,
                  live_clearance: Optional[Clearance]):
        denied = lambda reason: PredictionCheck(False, reason, math.inf, 0.)
        if self.goal is None or forecast is None:
            return denied("no_active_prediction")
        if live_clearance is None:
            return denied("local_evidence_missing")
        if (not np.isfinite((forecast.sim_s, forecast.received_wall_s, sim_s, wall_s)).all()
                or forecast.sim_s <= self.issued_sim_s
                or not 0 <= sim_s - forecast.sim_s <= .60
                or not 0 <= wall_s - forecast.received_wall_s <= .55):
            return denied("stale_prediction")
        if not np.isfinite(forecast.goal).all():
            return denied("invalid_forecast_goal")
        yaw_diff = math.remainder(self.goal[2] - forecast.goal[2], math.tau)
        if math.dist(self.goal[:2], forecast.goal[:2]) > .025 or abs(yaw_diff) > .04:
            return denied("prediction_for_previous_goal")
        if not forecast.selected:
            return denied("policy_holding")
        return self.turn.check(forecast.pose, forecast.local_waypoints, rejoin=self.rejoin,
                               live_clearance=live_clearance)


@dataclass(frozen=True)
class TurnDecision:
    allow_motion: bool
    goal: Optional[Pose] = None
    request_idle: bool = False
    reason: str = ""
    predicted_deviation_m: Optional[float] = None


class TurnExecution:
    """Relay gate for one turn in a larger task.

    The caller sends a returned goal once, applies zero when permission is absent,
    and acknowledges the upper-layer idle handshake only after the policy confirms
    its old command is cleared. Coverage and route stage stay with the caller.
    """

    def __init__(self, turn: NorthTurn):
        self.turn = turn
        self.interlock = TurnInterlock(turn)
        self.protected = False
        self.awaiting_idle = False
        self.correcting = False
        self.attempts = []
        self.progress_station = 0.

    def protection_stop(self):
        """Latch a recoverable protection event immediately; contacts are handled by the caller."""
        if not self.protected:
            self.interlock.hold()
            self.protected = True
            self.awaiting_idle = False

    def _issue(self, goal, sim_s, reason, predicted=None, *, rejoin=False):
        self.interlock.issue(goal, sim_s, rejoin=rejoin)
        return TurnDecision(False, goal=goal, reason=reason, predicted_deviation_m=predicted)

    def step(self, pose: Pose, sim_s: float, wall_s: float, nominal_goal: Pose,
             forecast: Optional[Forecast], live_clearance: Optional[Clearance],
             *, contact_clear: bool, stopped_s=0., idle_ack=False):
        if not contact_clear or live_clearance is None or not np.isfinite(pose).all():
            return TurnDecision(False, reason="local_evidence_missing" if contact_clear else "contact_or_unknown")
        if self.protected:
            candidate = self.turn.forward_goal(
                pose, rejoin=True, stopped_s=stopped_s, live_clearance=live_clearance, attempted=self.attempts)
            if candidate is None:
                return TurnDecision(False, reason="waiting_for_verified_rejoin")
            if not self.awaiting_idle or not idle_ack:
                request = not self.awaiting_idle
                self.awaiting_idle = True
                return TurnDecision(False, request_idle=request, reason="waiting_for_idle_ack")
            self.protected = self.awaiting_idle = False
            self.correcting = True
            self.attempts.append(candidate.station_m)
            return self._issue(candidate.pose, sim_s, "upper_layer_rejoin", rejoin=True)

        (station,), (deviation,) = self.turn.locate(pose[:2])
        if station - self.progress_station >= .35:
            self.progress_station = station
            self.attempts.clear()
        if self.interlock.rejoin and deviation < self.turn.corridor_m - .04:
            self.interlock.rejoin = False
        if deviation > self.turn.corridor_m and not self.interlock.rejoin:
            self.protection_stop()
            return TurnDecision(False, reason="corridor_protection")
        current = self.interlock.goal
        needs_goal = (current is None or (
            math.dist(pose[:2], current[:2]) < .55
            and math.dist(current[:2], nominal_goal[:2]) > .15))
        if needs_goal:
            if self.correcting:
                candidate = self.turn.forward_goal(pose, live_clearance=live_clearance, attempted=self.attempts)
                if candidate:
                    self.attempts.append(candidate.station_m)
                    return self._issue(candidate.pose, sim_s, "staged_turn_goal")
                if self.turn.s[-1] - station < .30:
                    return self._issue(nominal_goal, sim_s, "turn_exit_goal")
                self.protection_stop()
                return TurnDecision(False, reason="no_verified_forward_goal")
            return self._issue(nominal_goal, sim_s, "nominal_goal")

        result = self.interlock.authorize(forecast, sim_s, wall_s, live_clearance)
        if result.allowed:
            return TurnDecision(True, reason="checked_prediction", predicted_deviation_m=result.max_deviation_m)
        if result.reason != "predicted_corridor_exit":
            if result.reason == "predicted_obstacle":
                self.protection_stop()
            return TurnDecision(False, reason=result.reason)
        candidate = self.turn.forward_goal(pose, live_clearance=live_clearance, attempted=self.attempts)
        if candidate is None:
            self.protection_stop()
            return TurnDecision(False, reason="no_verified_forward_goal", predicted_deviation_m=result.max_deviation_m)
        self.correcting = True
        self.attempts.append(candidate.station_m)
        return self._issue(candidate.pose, sim_s, "prediction_replaced_goal", result.max_deviation_m)
