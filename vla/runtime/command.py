"""局部路点到速度指令的纯动作 adapter。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .types import ActionDecision


@dataclass(frozen=True)
class CommandAdapterConfig:
    max_v: float = 0.45
    max_w: float = 0.8
    lookahead: float = 0.7
    stop_dist: float = 0.5


class TrajectoryCommandAdapter:
    """把 base_link 路点转换为底盘适配器使用的 ``(v, w)``。"""

    def __init__(self, config: CommandAdapterConfig | None = None):
        self.config = config or CommandAdapterConfig()

    def compute(self, decision: ActionDecision, goal_distance: float | None = None,
                use_goal: bool = False) -> tuple[float, float]:
        if decision.status != "execute" or decision.waypoints.shape[0] == 0:
            return 0.0, 0.0
        points = np.vstack([np.zeros((1, 2), dtype=np.float32), decision.waypoints])
        segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(segments)])
        if cumulative[-1] <= self.config.lookahead:
            tx, ty = points[-1]
        else:
            j = int(np.searchsorted(cumulative, self.config.lookahead))
            ratio = (self.config.lookahead - cumulative[j - 1]) / max(
                cumulative[j] - cumulative[j - 1], 1e-6)
            tx, ty = points[j - 1] + ratio * (points[j] - points[j - 1])
        lookahead = max(math.hypot(float(tx), float(ty)), 1e-3)
        alpha = math.atan2(float(ty), float(tx))
        v = min(decision.speed_limit, max(0.0, float(decision.waypoints[0, 0]) / 0.5))
        if use_goal and goal_distance is not None and goal_distance < 1.2:
            v = min(v, max(0.06, 0.45 * goal_distance))
        elif decision.stop_intent:
            v = min(v, max(0.0, 0.5 * (1.0 - decision.stop_probability)))
        if v < 0.05:
            if abs(alpha) > 0.4:
                return 0.0, max(-self.config.max_w, min(self.config.max_w, 0.8 * alpha))
            if goal_distance is None or goal_distance > 1.0:
                v = 0.08
        w = 2.0 * v * math.sin(alpha) / lookahead
        return v, max(-self.config.max_w, min(self.config.max_w, w))
