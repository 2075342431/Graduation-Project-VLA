"""局部驾驶运行时的领域数据类型。

这些类型不依赖 ROS、Torch 或具体模型，因而也是离线回放的测试接口。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class CameraObservation:
    """一个相机的观测及其有效性说明。"""

    image: Any = None
    valid: bool = False
    reason: str = "missing"
    timestamp: float | None = None


@dataclass(frozen=True)
class VehicleState:
    """车辆状态，使用车体坐标系的速度和当前任务状态。"""

    timestamp: float
    speed: float = 0.0
    yaw_rate: float = 0.0
    position: tuple[float, float] | None = None
    yaw: float | None = None


@dataclass(frozen=True)
class RuntimeObservation:
    """运行时一次决策所需的多传感器快照。"""

    timestamp: float
    cameras: Mapping[str, CameraObservation] = field(default_factory=dict)
    lidar_ranges: np.ndarray | None = None
    lidar_timestamp: float | None = None
    lidar_valid: bool = False
    lidar_angle_min: float = -3.141592653589793
    lidar_angle_increment: float = 0.017453292519943295
    vehicle: VehicleState | None = None


@dataclass(frozen=True)
class DrivingIntent:
    """上层传给局部驾驶运行时的语言和技能意图。"""

    language: str = ""
    skill: str = "transit"
    target_hint: str = ""
    speed_limit: float | None = None
    stop_requested: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionFeedback:
    """上一动作的执行结果与安全事件。"""

    action_id: str | None = None
    applied: bool = False
    safety_flags: tuple[str, ...] = ()
    collision: bool = False
    reached: bool = False
    deviation: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class ActionDecision:
    """带有效期的局部动作块。

    ``waypoints`` 为车体坐标系下的 ``(x, y)`` 路点序列。``status`` 可为
    ``execute``、``hold``、``recover`` 或 ``replan``。
    """

    action_id: str
    waypoints: np.ndarray
    speed_limit: float
    stop_intent: bool
    issued_at: float
    valid_until: float
    source: str
    frame: str = "base_link"
    status: str = "execute"
    reason: str = ""
    stop_probability: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        waypoints = np.asarray(self.waypoints)
        if waypoints.ndim != 2 or waypoints.shape[1] != 2:
            raise ValueError("waypoints must have shape (N, 2)")
        if not np.isfinite(waypoints).all():
            raise ValueError("waypoints must contain finite values")
        if self.frame != "base_link":
            raise ValueError(f"unsupported waypoint frame: {self.frame}")
        if self.speed_limit < 0.0:
            raise ValueError("speed_limit must be non-negative")
        if self.valid_until < self.issued_at:
            raise ValueError("valid_until must be >= issued_at")
        if self.status not in {"execute", "hold", "recover", "replan"}:
            raise ValueError(f"unsupported action status: {self.status}")

    @classmethod
    def hold(cls, now: float, reason: str, source: str = "runtime") -> "ActionDecision":
        return cls(
            action_id=f"hold-{now:.6f}",
            waypoints=np.zeros((0, 2), dtype=np.float32),
            speed_limit=0.0,
            stop_intent=True,
            issued_at=now,
            valid_until=now,
            source=source,
            frame="base_link",
            status="hold",
            reason=reason,
        )

    @classmethod
    def recover(cls, now: float, reason: str, source: str = "runtime") -> "ActionDecision":
        return cls(
            action_id=f"recover-{now:.6f}",
            waypoints=np.zeros((0, 2), dtype=np.float32),
            speed_limit=0.0,
            stop_intent=True,
            issued_at=now,
            valid_until=now,
            source=source,
            frame="base_link",
            status="recover",
            reason=reason,
        )
