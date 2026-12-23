"""局部驾驶运行时的闭环实现。"""

from __future__ import annotations

from collections.abc import Callable

from .safety import SafetyAdapter
from .types import (
    ActionDecision,
    DrivingIntent,
    ExecutionFeedback,
    RuntimeObservation,
)


Predictor = Callable[[RuntimeObservation, DrivingIntent, ExecutionFeedback | None, float], ActionDecision | None]


class LocalDrivingRuntime:
    """把模型候选动作、安全检查和执行回执收拢到一个 seam。"""

    def __init__(self, predictor: Predictor, safety: SafetyAdapter,
                 deviation_threshold: float = 0.35):
        self.predictor = predictor
        self.safety = safety
        self.deviation_threshold = float(deviation_threshold)
        self.last_decision: ActionDecision | None = None

    def step(self, observation: RuntimeObservation, intent: DrivingIntent,
             feedback: ExecutionFeedback | None = None,
             now: float | None = None) -> ActionDecision:
        timestamp = observation.timestamp if now is None else float(now)
        if feedback is not None and feedback.collision:
            decision = ActionDecision.recover(timestamp, "collision_feedback")
            self.last_decision = decision
            return decision
        if (feedback is not None and feedback.deviation is not None
                and abs(float(feedback.deviation)) > self.deviation_threshold):
            decision = ActionDecision.recover(timestamp, "deviation_feedback")
            self.last_decision = decision
            return decision
        if feedback is not None and feedback.reached:
            decision = ActionDecision.hold(timestamp, "goal_reached")
            self.last_decision = decision
            return decision
        if intent.stop_requested:
            decision = ActionDecision.hold(timestamp, "stop_requested")
            self.last_decision = decision
            return decision
        candidate = self.predictor(observation, intent, feedback, timestamp)
        if candidate is None:
            decision = ActionDecision.hold(timestamp, "no_new_action")
            self.last_decision = decision
            return decision
        if timestamp > candidate.valid_until:
            decision = ActionDecision.hold(timestamp, "action_stale")
            self.last_decision = decision
            return decision

        safety = self.safety.inspect(observation, candidate, timestamp)
        if not safety.allowed:
            decision = ActionDecision.hold(timestamp, safety.reason, source="safety")
            self.last_decision = decision
            return decision

        if candidate.stop_intent:
            decision = ActionDecision.hold(timestamp, "stop_intent", source=candidate.source)
            self.last_decision = decision
            return decision

        if safety.flags:
            candidate = ActionDecision(
                action_id=candidate.action_id,
                waypoints=candidate.waypoints,
                speed_limit=candidate.speed_limit,
                stop_intent=candidate.stop_intent,
                issued_at=candidate.issued_at,
                valid_until=candidate.valid_until,
                source=candidate.source,
                status=candidate.status,
                reason=candidate.reason,
                stop_probability=candidate.stop_probability,
                metadata={**candidate.metadata, "safety_flags": safety.flags},
            )
        self.last_decision = candidate
        return candidate
