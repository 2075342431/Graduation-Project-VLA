"""局部驾驶运行时的独立安全 adapter。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .types import ActionDecision, RuntimeObservation


@dataclass(frozen=True)
class SafetyConfig:
    mode: str = "full"
    min_front_range: float = 0.35
    release_front_range: float = 0.44
    lidar_max_age: float = 0.45
    max_action_age: float = 1.0
    front_half_width_deg: float = 20.0
    dead_beam_fraction: float = 0.02
    min_valid_range: float = 0.06

    def __post_init__(self):
        if self.mode not in {"full", "observe", "off"}:
            raise ValueError(f"unsupported safety mode: {self.mode}")
        if not (0.0 < self.min_front_range < self.release_front_range):
            raise ValueError("require 0 < min_front_range < release_front_range")
        if self.lidar_max_age <= 0.0 or self.max_action_age <= 0.0:
            raise ValueError("timeout values must be positive")
        if not (0.0 < self.front_half_width_deg <= 90.0):
            raise ValueError("front_half_width_deg must be in (0, 90]")
        if not (0.0 < self.dead_beam_fraction <= 1.0):
            raise ValueError("dead_beam_fraction must be in (0, 1]")


@dataclass(frozen=True)
class SafetyResult:
    allowed: bool
    flags: tuple[str, ...] = ()
    reason: str = ""


class SafetyAdapter:
    """检查雷达新鲜度、前向净空和动作有效期。

    ``full`` 会拦截并停车，``observe`` 只记录检查结果，``off`` 不拦截但
    仍返回事件标记。安全 adapter 不读取 VLM 文本，也不改变任务进度。
    """

    def __init__(self, config: SafetyConfig | None = None):
        self.config = config or SafetyConfig()
        self._hold = True

    def inspect(self, observation: RuntimeObservation,
                action: ActionDecision, now: float) -> SafetyResult:
        lidar_flags: list[str] = []
        action_flags: list[str] = []
        if not observation.lidar_valid or observation.lidar_ranges is None:
            lidar_flags.append("lidar_invalid")
        elif observation.lidar_timestamp is None or now - observation.lidar_timestamp > self.config.lidar_max_age:
            lidar_flags.append("lidar_stale")
        else:
            values = np.asarray(observation.lidar_ranges, dtype=np.float32).reshape(-1)
            finite_fraction = float(np.count_nonzero(np.isfinite(values))) / max(values.size, 1)
            if values.size == 0 or finite_fraction < self.config.dead_beam_fraction:
                lidar_flags.append("lidar_dead")
            else:
                front, front_issue = self._front_min_range(
                    values,
                    observation.lidar_angle_min,
                    observation.lidar_angle_increment,
                    self.config.front_half_width_deg,
                    self.config.min_valid_range,
                )
                if front_issue:
                    lidar_flags.append(front_issue)
                if self._hold:
                    if front < self.config.release_front_range:
                        if not front_issue:
                            lidar_flags.append("clearance_below_release")
                elif front < self.config.min_front_range:
                    if not front_issue:
                        lidar_flags.append("front_blocked")

        if now > action.valid_until:
            action_flags.append("action_stale")
        elif now - action.issued_at > self.config.max_action_age:
            action_flags.append("action_too_old")
        if action.speed_limit < 0.0:
            action_flags.append("invalid_speed_limit")

        flags = lidar_flags + action_flags
        lidar_blocked = bool(lidar_flags)
        if self.config.mode == "full":
            # 滞回状态只跟踪雷达遮挡，不让动作过期/无效永久污染下一次放行。
            self._hold = lidar_blocked
            blocked = lidar_blocked or bool(action_flags)
            return SafetyResult(not blocked, tuple(flags), ";".join(flags))
        return SafetyResult(True, tuple(flags), ";".join(flags))

    @staticmethod
    def _front_min_range(ranges: np.ndarray, angle_min: float,
                         angle_increment: float, half_width_deg: float,
                         min_valid_range: float) -> tuple[float, str]:
        values = np.asarray(ranges, dtype=np.float32).reshape(-1)
        if values.size == 0:
            return float("inf"), "lidar_empty"
        if not angle_increment:
            return float("inf"), "lidar_invalid_angle"
        angles = float(angle_min) + np.arange(values.size, dtype=np.float32) * float(angle_increment)
        bearing = np.abs((angles + math.pi) % (2.0 * math.pi) - math.pi)
        sector = values[bearing <= math.radians(half_width_deg)]
        if sector.size == 0:
            return float("inf"), "blind_front_sector"
        valid = sector[np.isfinite(sector) & (sector >= min_valid_range)]
        if not valid.size:
            if np.all(np.isposinf(sector)):
                return float("inf"), ""
            return float("inf"), "invalid_front"
        return float(valid.min()), ""
