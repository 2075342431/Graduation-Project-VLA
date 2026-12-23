import unittest

import numpy as np

from vla.runtime import (
    ActionDecision,
    DrivingIntent,
    LocalDrivingRuntime,
    RuntimeObservation,
    SafetyAdapter,
    SafetyConfig,
)


def action(now):
    return ActionDecision(
        action_id="a1",
        waypoints=np.asarray([[0.5, 0.0]], dtype=np.float32),
        speed_limit=0.3,
        stop_intent=False,
        issued_at=now,
        valid_until=now + 1.0,
        source="test",
    )


def clear_observation(now=10.0, front=5.0):
    return RuntimeObservation(
        timestamp=now,
        lidar_ranges=np.full(181, front, dtype=np.float32),
        lidar_timestamp=now,
        lidar_valid=True,
    )


class LocalDrivingRuntimeTests(unittest.TestCase):
    def make_runtime(self, mode="full", predictor=None):
        predictor = predictor or (lambda observation, intent, feedback, now: action(now))
        return LocalDrivingRuntime(predictor, SafetyAdapter(SafetyConfig(mode=mode)))

    def test_runtime_returns_candidate_when_safety_is_clear(self):
        result = self.make_runtime().step(clear_observation(), DrivingIntent(), now=10.0)
        self.assertEqual(result.status, "execute")
        self.assertEqual(result.source, "test")

    def test_runtime_holds_on_invalid_lidar_in_full_mode(self):
        result = self.make_runtime().step(
            RuntimeObservation(timestamp=10.0, lidar_valid=False),
            DrivingIntent(), now=10.0,
        )
        self.assertEqual(result.status, "hold")
        self.assertIn("lidar_invalid", result.reason)

    def test_observe_mode_keeps_action_and_records_flag(self):
        result = self.make_runtime("observe").step(
            RuntimeObservation(timestamp=10.0), DrivingIntent(), now=10.0,
        )
        self.assertEqual(result.status, "execute")
        self.assertEqual(result.metadata["safety_flags"], ("lidar_invalid",))

    def test_stale_candidate_becomes_hold(self):
        result = self.make_runtime("off", lambda *args: None).step(
            clear_observation(), DrivingIntent(), now=10.0,
        )
        self.assertEqual(result.status, "hold")
        self.assertEqual(result.reason, "no_new_action")

    def test_expired_candidate_is_hold_even_in_off_mode(self):
        expired = ActionDecision("old", np.asarray([[0.4, 0.0]]), 0.3, False, 9.0, 9.5, "test")
        result = self.make_runtime("off", lambda *args: expired).step(
            clear_observation(), DrivingIntent(), now=10.0,
        )
        self.assertEqual(result.status, "hold")
        self.assertEqual(result.reason, "action_stale")

    def test_collision_feedback_requests_recovery(self):
        from vla.runtime import ExecutionFeedback
        result = self.make_runtime("full").step(
            clear_observation(), DrivingIntent(),
            feedback=ExecutionFeedback(collision=True), now=10.0,
        )
        self.assertEqual(result.status, "recover")
        self.assertEqual(result.reason, "collision_feedback")

    def test_deviation_feedback_requests_recovery(self):
        from vla.runtime import ExecutionFeedback
        result = self.make_runtime("full").step(
            clear_observation(), DrivingIntent(),
            feedback=ExecutionFeedback(deviation=0.8), now=10.0,
        )
        self.assertEqual(result.status, "recover")
        self.assertEqual(result.reason, "deviation_feedback")

    def test_stop_intent_holds_even_when_safety_is_off(self):
        def predictor(observation, intent, feedback, now):
            return ActionDecision(
                "a", np.asarray([[0.2, 0.0]]), 0.3, True, now, now + 1.0, "test")

        result = self.make_runtime("off", predictor).step(
            clear_observation(), DrivingIntent(), now=10.0,
        )
        self.assertEqual(result.status, "hold")
        self.assertEqual(result.reason, "stop_intent")

    def test_safety_hysteresis_releases_only_after_release_range(self):
        runtime = self.make_runtime("full")
        self.assertEqual(runtime.step(clear_observation(front=0.30), DrivingIntent(), now=10.0).status, "hold")
        self.assertEqual(runtime.step(clear_observation(front=0.40), DrivingIntent(), now=10.1).status, "hold")
        self.assertEqual(runtime.step(clear_observation(front=0.50), DrivingIntent(), now=10.2).status, "execute")


if __name__ == "__main__":
    unittest.main()
