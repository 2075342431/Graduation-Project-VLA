"""Confirm that a refined-orchard reset produced settled, fresh observations."""

import json
import math
import uuid

RESET_REQUEST = "/agri/reset_request"
RESET_APPLIED = "/agri/reset_applied"
POLICY_IDLE = "/agri/policy_idle"
POLICY_SAFETY_STOP = "/agri/policy_safety_stop"


def stamp_s(message):
    stamp = message.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


def offset_spawn(spawn, lateral, yaw_offset):
    x, y, yaw = spawn
    return (x - math.sin(yaw) * lateral, y + math.cos(yaw) * lateral, yaw + yaw_offset)


class StartObservations:
    def __init__(self):
        self.ack = None
        self.rgb = -math.inf
        self.scan = -math.inf
        self.previous = None
        self.stable_since = None

    def update(self, odom, target):
        stamp, x, y, yaw, speed, yaw_rate = odom
        if stamp <= self.ack:
            return False
        if self.previous is not None:
            age = stamp - self.previous[0]
            if age == 0:
                return self.ready()
            if not 0 < age <= 0.25:
                self.stable_since = None
            else:
                speed = max(abs(speed), math.hypot(x - self.previous[1], y - self.previous[2]) / age)
        self.previous = odom
        good = (math.hypot(x - target[0], y - target[1]) <= 0.06
                and abs(math.remainder(yaw - target[2], math.tau)) <= 0.06
                and abs(speed) <= 0.05 and abs(yaw_rate) <= 0.08)
        if not good:
            self.stable_since = None
        elif self.stable_since is None:
            self.stable_since = stamp
        return self.ready()

    def ready(self):
        if self.stable_since is None:
            return False
        stamp = self.previous[0]
        return (stamp - self.stable_since >= 0.35
                and self.rgb > self.stable_since and self.scan > self.stable_since
                and abs(self.rgb - stamp) <= 0.15 and abs(self.scan - stamp) <= 0.15)


class EpisodeStart:
    def __init__(self, node):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, LaserScan
        from std_msgs.msg import String

        self.message = String
        self.node = node
        self.obs = StartObservations()
        self.token = None
        self.scene_id = None
        self.failure = None
        self.pub = node.create_publisher(String, RESET_REQUEST, 10)
        node.create_subscription(String, RESET_APPLIED, self.on_applied, 10)
        node.create_subscription(Image, "/camera/color/image_raw",
                                 self.on_rgb, qos_profile_sensor_data)
        node.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)

    def on_rgb(self, message):
        if message.width and message.height and len(message.data):
            self.obs.rgb = max(self.obs.rgb, stamp_s(message))

    def on_scan(self, message):
        if any(math.isfinite(r) and r > 0 for r in message.ranges):
            self.obs.scan = max(self.obs.scan, stamp_s(message))

    def on_applied(self, message):
        data = json.loads(message.data)
        if data["token"] == self.token:
            if data["scene_id"] == self.scene_id:
                self.obs.ack = float(data["stamp"])
            else:
                self.failure = "reset_scene_mismatch"

    def confirm(self, task, target, read_odom):
        self.obs = StartObservations()
        self.token = uuid.uuid4().hex
        self.scene_id = task["scene_id"]
        self.failure = None
        self.node.spin_until(lambda: self.pub.get_subscription_count() == 1, 2, wall_guard=7)
        if self.pub.get_subscription_count() != 1:
            return "reset_bridge_not_unique"
        self.pub.publish(self.message(data=json.dumps({"token": self.token, "pose": target})))
        ready = self.node.spin_until(lambda: self.failure or self.obs.ack is not None, 4, wall_guard=12)
        if self.failure:
            return self.failure
        if not ready or self.obs.ack is None:
            return "reset_ack_timeout"

        def settled():
            odom = read_odom()
            return odom is not None and self.obs.update(odom, target)

        if not self.node.spin_until(settled, 8, wall_guard=25):
            return "reset_observations_timeout"
        return None
