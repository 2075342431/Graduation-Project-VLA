"""V4 局部驾驶运行时。

运行时只处理观测、任务意图、动作块和执行回执。ROS 与模型推理由
adapter 接入，便于离线回放和闭环测试。
"""

from .local_driver import LocalDrivingRuntime
from .command import CommandAdapterConfig, TrajectoryCommandAdapter
from .safety import SafetyAdapter, SafetyConfig
from .types import (
    ActionDecision,
    CameraObservation,
    DrivingIntent,
    ExecutionFeedback,
    RuntimeObservation,
    VehicleState,
)

__all__ = [
    "ActionDecision",
    "CommandAdapterConfig",
    "CameraObservation",
    "DrivingIntent",
    "ExecutionFeedback",
    "LocalDrivingRuntime",
    "RuntimeObservation",
    "SafetyAdapter",
    "SafetyConfig",
    "TrajectoryCommandAdapter",
    "VehicleState",
]
