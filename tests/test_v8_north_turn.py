import math
import unittest

import numpy as np

from scripts.research.v8_topology.north_turn import Forecast, NorthTurn, TurnExecution, TurnInterlock


def available(_):
    return 3.


def toy_turn():
    # The surveyed straight, 1.5 m radius left arc and western exit.
    angle = np.linspace(0., math.pi/2, 80)
    arc = np.column_stack((7.75 + 1.5*np.cos(angle), 21.8 + 1.5*np.sin(angle)))
    return NorthTurn(np.vstack(([9.25, 17.5], arc, [5.7, 23.3])), available)


def in_vehicle_frame(world, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (np.asarray(world) - pose[:2]) @ np.array([[c, -s], [s, c]])


class NorthTurnTests(unittest.TestCase):
    def test_early_left_curve_is_rejected_before_car_reaches_limit(self):
        turn = toy_turn()
        pose = (8.6998, 21.518, 1.955)
        points = [[8.616,21.683],[8.526,21.821],[8.415,21.904],[8.251,22.028],
                  [8.148,22.114],[7.998,22.226],[7.82,22.32],[7.65,22.42],
                  [7.44,22.55],[7.28,22.62]]
        result = turn.check(pose, in_vehicle_frame(points, pose))
        self.assertEqual(result.reason, "predicted_corridor_exit")
        self.assertGreater(result.max_deviation_m, turn.corridor_m)
        goal = turn.forward_goal(pose, live_clearance=available)
        self.assertIsNotNone(goal)
        self.assertGreater(goal.pose[1], pose[1])

    def test_an_approved_goal_still_requires_a_fresh_matching_prediction(self):
        turn = toy_turn()
        interlock = TurnInterlock(turn)
        pose = (9.25,19.2,math.pi/2)
        goal = (9.25,20.5,math.pi/2)
        interlock.issue(goal, 3.)
        path = np.column_stack((np.arange(.2,1.4,.2), np.zeros(6)))
        forecast = Forecast(3.2,1.,pose,goal,path,True)
        self.assertTrue(interlock.authorize(forecast,3.3,1.1,available).allowed)
        self.assertEqual(interlock.authorize(forecast,4.,1.1,available).reason, "stale_prediction")
        self.assertEqual(interlock.authorize(forecast,3.3,1.1,None).reason, "local_evidence_missing")
        interlock.issue((9.25,20.6,math.pi/2),3.1)
        self.assertEqual(interlock.authorize(forecast,3.3,1.1,available).reason,
                         "prediction_for_previous_goal")
        malformed = Forecast(3.2,1.,pose,(9.25,20.6,math.inf),path,True)
        self.assertEqual(interlock.authorize(malformed,3.3,1.1,available).reason, "invalid_forecast_goal")
        interlock.hold()
        self.assertFalse(interlock.authorize(forecast,3.3,1.1,available).allowed)

    def test_rejoin_requires_stationary_and_clear_local_observation(self):
        turn = toy_turn()
        pose = (8.289,22.155,2.38)
        self.assertIsNone(turn.forward_goal(pose,rejoin=True,stopped_s=.40,live_clearance=available))
        self.assertIsNone(turn.forward_goal(pose,rejoin=True,stopped_s=.60))
        self.assertIsNone(turn.forward_goal(pose,rejoin=True,stopped_s=math.nan,live_clearance=available))
        self.assertIsNone(turn.forward_goal(pose,rejoin=True,stopped_s=.60,live_clearance=lambda _: .30))
        goal = turn.forward_goal(pose,rejoin=True,stopped_s=.60,live_clearance=available)
        self.assertIsNotNone(goal)
        self.assertGreater(goal.min_clearance_m, .60)
        self.assertTrue(turn.check(pose, in_vehicle_frame(np.linspace(pose[:2],goal.pose[:2],12)[1:],pose),
                                   rejoin=True, live_clearance=available).allowed)

    def test_rejected_prediction_changes_goal_without_relaying_old_motion(self):
        executed = TurnExecution(toy_turn())
        pose = (8.6998, 21.518, 1.955)
        nominal = (7.739, 23.3, math.pi)
        self.assertEqual(executed.step(pose,3.,1.,nominal,None,available,contact_clear=True).goal,nominal)
        curve = [[8.616,21.683],[8.526,21.821],[8.415,21.904],[8.251,22.028],
                 [8.148,22.114],[7.998,22.226],[7.82,22.32],[7.65,22.42]]
        old = Forecast(3.2,1.1,pose,nominal,in_vehicle_frame(curve,pose),True)
        decision = executed.step(pose,3.3,1.15,nominal,old,available,contact_clear=True)
        self.assertFalse(decision.allow_motion)
        self.assertIsNotNone(decision.goal)
        self.assertNotEqual(decision.goal,nominal)
        self.assertEqual(decision.reason,"prediction_replaced_goal")
        self.assertFalse(executed.step(pose,3.4,1.23,nominal,old,available,contact_clear=True).allow_motion)
        line = np.linspace(pose[:2],decision.goal[:2],12)[1:]
        fresh = Forecast(3.5,1.3,pose,decision.goal,in_vehicle_frame(line,pose),True)
        self.assertTrue(executed.step(pose,3.6,1.35,nominal,fresh,available,contact_clear=True).allow_motion)

    def test_protection_requires_idle_confirmation_and_fresh_prediction_to_resume(self):
        executed = TurnExecution(toy_turn())
        pose = (8.289,22.155,2.38)
        nominal = (7.739,23.3,math.pi)
        executed.protection_stop()
        self.assertFalse(executed.step(pose,5.,2.,nominal,None,available,
                                       contact_clear=True,stopped_s=.20).request_idle)
        pending = executed.step(pose,5.4,2.4,nominal,None,available,contact_clear=True,stopped_s=.60)
        self.assertTrue(pending.request_idle)
        self.assertIsNone(pending.goal)
        resumed = executed.step(pose,5.5,2.5,nominal,None,available,contact_clear=True,
                                stopped_s=.70,idle_ack=True)
        self.assertEqual(resumed.reason,"upper_layer_rejoin")
        self.assertFalse(resumed.allow_motion)
        line = np.linspace(pose[:2],resumed.goal[:2],12)[1:]
        fresh = Forecast(5.7,2.7,pose,resumed.goal,in_vehicle_frame(line,pose),True)
        self.assertTrue(executed.step(pose,5.8,2.8,nominal,fresh,available,contact_clear=True).allow_motion)
        self.assertFalse(executed.step(pose,5.8,2.8,nominal,fresh,available,contact_clear=False).allow_motion)

    def test_predictions_avoid_static_and_lidar_cleared_path_obstacles(self):
        turn = toy_turn()
        line = np.column_stack((np.arange(.2,1.4,.2), np.zeros(6)))
        pose = (9.25,19.2,math.pi/2)
        self.assertEqual(turn.check(pose,line,live_clearance=lambda _: .30).reason,"predicted_obstacle")
        self.assertIsNone(turn.forward_goal(pose,live_clearance=lambda _: .30))
        self.assertEqual(turn.check(pose, [[1.2,0]]).reason,"discontinuous_prediction")


if __name__ == "__main__":
    unittest.main()
