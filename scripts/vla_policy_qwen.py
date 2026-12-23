"""Closed-loop VLA policy using frozen Qwen3-VL features + a small action head.

Subscribes: /camera/color/image_raw, /odom, /scan, /task/instruction, /vla/goal
Publishes:  /cmd_vel  (stop Nav2 or remap it before using this node)

The VLM runs at the control rate (default 10 Hz), not at camera rate. Image
callbacks only keep the latest frame. A pure-pursuit controller turns the
predicted 10 local waypoints into (v, w); the front lidar sector is a hard stop.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from PIL import Image
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image as RosImage, LaserScan
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.runtime import (  # noqa: E402
    ActionDecision,
    CameraObservation,
    CommandAdapterConfig,
    DrivingIntent,
    ExecutionFeedback,
    LocalDrivingRuntime,
    RuntimeObservation,
    SafetyAdapter,
    SafetyConfig,
    TrajectoryCommandAdapter,
    VehicleState,
)
from vla.backbones.qwen3vl import Qwen3VLBackbone  # noqa: E402
from vla.model_qwen import QwenVLAHead  # noqa: E402

GOAL_SCALE = 5.0
CAMERA_NAMES = ("front", "left", "right", "rear")


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def image_to_pil(msg):
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if msg.encoding.lower() in ("rgb8", "rgba8"):
        rgb = arr[..., :3]
    else:
        rgb = arr[..., :3][..., ::-1]
    return Image.fromarray(np.ascontiguousarray(rgb))


class QwenPolicy(Node):
    def __init__(self, args):
        super().__init__("vla_policy_qwen")
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        self.config = ckpt["config"]
        bb = self.config["backbone"]
        self.use_goal = bool(self.config.get("use_goal", False))
        self.backbone = Qwen3VLBackbone(
            model_path=bb["model"], max_edge=bb.get("max_edge", 448),
            pooling=bb.get("pooling", "last_token"), device=self.device,
            revision=bb.get("revision"), attn=bb.get("attn", "sdpa"),
        )
        self.model = QwenVLAHead(
            feature_dim=int(bb["feature_dim"]),
            num_waypoints=int(self.config["num_waypoints"]),
            use_goal=self.use_goal,
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        print(f"policy: loaded {args.ckpt} (VLM max_edge={bb.get('max_edge')}, "
              f"feature_dim={bb['feature_dim']}, use_goal={self.use_goal})", flush=True)

        self.instruction = None
        self.latest_odom = None
        self.latest_scan = None
        self.latest_image = None
        self.latest_image_stamp = None
        self.latest_image_wall = None
        self.latest_camera_images = {name: None for name in CAMERA_NAMES}
        self.latest_camera_received = {name: None for name in CAMERA_NAMES}
        self.last_image_stamp = None
        self.goal = None
        self.prev_odom = None
        self.wps = None
        self.stop_prob = 0.0
        self.last_infer_wall = 0.0
        self.reached = False
        self.stop_ticks = 0
        self.instruction_sim = None
        self.last_pub = (0.0, 0.0)
        self.infer_ms = []
        self.tick_count = 0
        self.last_action_candidate = None
        safety_mode = args.safety_mode
        release_range = max(float(args.min_range) + 0.09, 0.44)
        self.runtime = LocalDrivingRuntime(
            self._runtime_predict,
            SafetyAdapter(SafetyConfig(mode=safety_mode, min_front_range=args.min_range,
                                       release_front_range=release_range,
                                       max_action_age=args.stale_s)),
        )
        self.command_adapter = TrajectoryCommandAdapter(CommandAdapterConfig(
            max_v=args.max_v, max_w=args.max_w, lookahead=args.lookahead,
            stop_dist=args.stop_dist,
        ))

        self.create_subscription(RosImage, "/camera/color/image_raw",
                                 self.on_image, qos_profile_sensor_data)
        for camera_name in ("left", "right", "rear"):
            self.create_subscription(
                RosImage, f"/camera/{camera_name}/color/image_raw",
                lambda msg, name=camera_name: self.on_camera(name, msg),
                qos_profile_sensor_data,
            )
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            String, "/task/instruction", self.on_instruction,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(PoseStamped, "/vla/goal", self.on_goal, 10)
        self.cmd_pub = self.create_publisher(Twist, args.topic, 10)
        self.create_timer(1.0 / args.rate, self.control_tick)
        # 仿真 RTF 可低至 0.25，桥接 0.5s 仿真时间无指令即停车；VLM 推理会阻塞
        # 控制循环 100–150ms，必须用独立高频定时器重复最近指令喂看门狗。
        self.create_timer(1.0 / args.cmd_rate, self.feed_watchdog)

        if args.instruction:
            self.set_instruction(args.instruction)
        if args.goal:
            if not self.use_goal:
                print("policy: --goal 被忽略（checkpoint 是 goal-free 主方法）", flush=True)
            else:
                self.goal = (float(args.goal[0]), float(args.goal[1]))

    def set_instruction(self, text):
        text = (text or "").strip()
        self.instruction = text or None
        self.reached = False
        self.stop_ticks = 0
        self.wps = None
        self.last_pub = (0.0, 0.0)
        self.last_image_stamp = None
        self.last_action_candidate = None
        self.runtime.last_decision = None
        self.instruction_sim = None if self.latest_odom is None else self.latest_odom[0]
        print(f"policy: instruction -> {text!r}" if text else "policy: idle", flush=True)

    def on_instruction(self, msg):
        self.set_instruction(msg.data)

    def on_goal(self, msg):
        if not self.use_goal:
            print("policy: 收到 /vla/goal 但当前 checkpoint 不使用目标坐标，已忽略",
                  flush=True)
            return
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        self.reached = False

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        cur = (t, p.x, p.y, yaw_from_quat(q), m.twist.twist.linear.x,
               m.twist.twist.angular.z)
        if self.prev_odom is not None:
            dt = cur[0] - self.prev_odom[0]
            jump = math.hypot(cur[1] - self.prev_odom[1], cur[2] - self.prev_odom[2])
            if dt < -1e-3 or jump > 1.5:
                self.reached = False
                self.stop_ticks = 0
                self.last_pub = (0.0, 0.0)
                self.wps = None
                self.last_image_stamp = None
                self.last_action_candidate = None
                self.runtime.last_decision = None
        self.prev_odom = cur
        self.latest_odom = cur

    def on_scan(self, m):
        self.latest_scan = m

    def _runtime_observation(self):
        if self.latest_odom is None:
            vehicle = None
            timestamp = time.time()
        else:
            t, x, y, yaw, v, w = self.latest_odom
            timestamp = t
            vehicle = VehicleState(timestamp=t, speed=v, yaw_rate=w,
                                   position=(x, y), yaw=yaw)
        cameras = {}
        for name in CAMERA_NAMES:
            image = self.latest_camera_images.get(name)
            cameras[name] = CameraObservation(
                image=image,
                valid=image is not None,
                reason="ok" if image is not None else "missing_topic",
                timestamp=self.latest_camera_received.get(name),
            )
        scan = self.latest_scan
        if scan is None:
            return RuntimeObservation(timestamp=timestamp, cameras=cameras,
                                      vehicle=vehicle)
        scan_t = float(scan.header.stamp.sec) + float(scan.header.stamp.nanosec) * 1e-9
        return RuntimeObservation(
            timestamp=timestamp,
            cameras=cameras,
            lidar_ranges=np.asarray(scan.ranges, dtype=np.float32),
            lidar_timestamp=scan_t,
            lidar_valid=True,
            lidar_angle_min=float(scan.angle_min),
            lidar_angle_increment=float(scan.angle_increment),
            vehicle=vehicle,
        )

    def _runtime_predict(self, observation, intent, feedback, now):
        inferred = self._infer()
        if not inferred:
            return self.last_action_candidate
        if self.wps is None:
            return None
        candidate = ActionDecision(
            action_id=f"qwen-{self.tick_count}-{now:.6f}",
            waypoints=np.asarray(self.wps, dtype=np.float32),
            speed_limit=float(self.args.max_v),
            # 保留旧策略的减速阈值；真正停车由上层 stop_hold / 安全层决定。
            stop_intent=bool(self.stop_prob > 0.2),
            issued_at=now,
            valid_until=now + float(self.args.stale_s),
            source="omnivla_qwen",
            stop_probability=float(self.stop_prob),
        )
        self.last_action_candidate = candidate
        return candidate

    def on_image(self, msg):
        self.on_camera("front", msg)

    def on_camera(self, name, msg):
        self.latest_camera_images[name] = msg
        self.latest_camera_received[name] = time.time()
        if name == "front":
            self.latest_image = msg
            self.latest_image_stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            self.latest_image_wall = time.time()

    def _goal_tensor(self, x, y, yaw):
        if not self.use_goal or self.goal is None:
            return torch.zeros(3, dtype=torch.float32)
        dx, dy = self.goal[0] - x, self.goal[1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        return torch.tensor([(c * dx + s * dy) / GOAL_SCALE,
                             (-s * dx + c * dy) / GOAL_SCALE,
                             math.hypot(dx, dy) / GOAL_SCALE], dtype=torch.float32)

    def _infer(self):
        if self.latest_image is None or self.instruction is None or self.latest_odom is None:
            return False
        stamp = self.latest_image_stamp
        if stamp is not None and stamp == self.last_image_stamp:
            return False
        _, x, y, yaw, v, _ = self.latest_odom
        t0 = time.time()
        feature = self.backbone.encode(image_to_pil(self.latest_image), self.instruction)
        goal = self._goal_tensor(x, y, yaw)
        with torch.inference_mode():
            wp, stop_logit, _ = self.model(
                feature[None].to(self.device), goal[None].to(self.device),
                torch.tensor([[v]], dtype=torch.float32, device=self.device))
        self.wps = wp[0].float().cpu().numpy()
        self.stop_prob = float(torch.sigmoid(stop_logit[0]).item())
        self.last_infer_wall = time.time()
        self.last_image_stamp = stamp
        self.infer_ms.append(1000.0 * (time.time() - t0))
        if len(self.infer_ms) >= 20:
            ms = self.infer_ms[-50:]
            print(f"policy: infer n={len(self.infer_ms)} median={statistics.median(ms):.1f}ms "
                  f"p95={sorted(ms)[int(0.95 * (len(ms) - 1))]:.1f}ms "
                  f"tokens={self.backbone.last_tokens} stop={self.stop_prob:.2f}", flush=True)
        if self.args.verbose:
            print(f"policy: infer stop={self.stop_prob:.2f} wp0={self.wps[0].round(2)}",
                  flush=True)
        return True

    def _goal_dist(self):
        if self.goal is None or self.latest_odom is None:
            return None
        return math.hypot(self.goal[0] - self.latest_odom[1],
                          self.goal[1] - self.latest_odom[2])

    def _front_min_range(self):
        if self.latest_scan is None:
            return float("inf")
        s = self.latest_scan
        n = len(s.ranges)
        if n == 0:
            return float("inf")
        inc = s.angle_increment
        center = int(round((0.0 - s.angle_min) / inc)) % n if inc else 0
        half = max(1, int(round(math.radians(20.0) / abs(inc)))) if inc else 10
        idx = [(center + k) % n for k in range(-half, half + 1)]
        vals = np.asarray([s.ranges[i] for i in idx], dtype=np.float32)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        return float(vals.min()) if vals.size else float("inf")

    def _waypoint_cmd(self, runtime_decision=None):
        if self.wps is None:
            return 0.0, 0.0
        if runtime_decision is None:
            decision = ActionDecision(
                action_id="legacy-waypoint-adapter",
                waypoints=np.asarray(self.wps, dtype=np.float32),
                speed_limit=float(self.args.max_v),
                stop_intent=bool(self.stop_prob > 0.2),
                issued_at=0.0,
                valid_until=float("inf"),
                source="omnivla_qwen",
                stop_probability=float(self.stop_prob),
            )
        else:
            decision = runtime_decision
        return self.command_adapter.compute(
            decision, goal_distance=self._goal_dist(), use_goal=self.use_goal)

    def control_tick(self):
        if self.args.dry_run:
            if self.instruction is not None and self.latest_image is not None:
                self._infer()
            return
        now = time.time()
        front = self._front_min_range()
        sim_now = None if self.latest_odom is None else self.latest_odom[0]
        if self.instruction_sim is None and sim_now is not None:
            self.instruction_sim = sim_now

        if self.instruction is not None:
            warm = (sim_now is not None and self.instruction_sim is not None
                    and sim_now - self.instruction_sim >= 0.5)
            if warm and self.stop_prob >= self.args.stop_prob:
                self.stop_ticks += 1
            else:
                self.stop_ticks = 0
            if self.stop_ticks >= self.args.stop_hold:
                self.reached = True
                print(f"policy: stopped by stop head (p={self.stop_prob:.2f})", flush=True)

        idle = self.instruction is None
        # 推理先于 stale 判断：否则任何一次 >1s 的暂停都会把 stale 永久锁死，
        # 之后再也不会尝试推理。stale 只用于抑制输出，不阻塞恢复。
        runtime_decision = ActionDecision.hold(
            now if sim_now is None else sim_now,
            "idle" if idle else ("reached" if self.reached else "no_runtime_step"),
        )
        if not (idle or self.reached):
            runtime_now = sim_now if sim_now is not None else now
            runtime_decision = self.runtime.step(
                self._runtime_observation(),
                DrivingIntent(language=self.instruction or "", skill="transit"),
                ExecutionFeedback(reached=self.reached),
                now=runtime_now,
            )
            if runtime_decision.status != "execute":
                self.wps = None
            else:
                self.wps = runtime_decision.waypoints
                self.stop_prob = runtime_decision.stop_probability
        self.last_runtime_status = runtime_decision.status
        self.last_runtime_reason = runtime_decision.reason
        stale = self.last_infer_wall > 0 and now - self.last_infer_wall > self.args.stale_s
        if stale and runtime_decision.status == "execute":
            runtime_decision = ActionDecision.hold(
                now if sim_now is None else sim_now, "inference_stale")
            self.wps = None
        v = w = 0.0
        if (not idle and not self.reached
                and runtime_decision.status == "execute"):
            v, w = self._waypoint_cmd(runtime_decision)
            dist = self._goal_dist()
            if (self.use_goal and dist is not None
                    and dist < self.args.stop_dist):
                v = w = 0.0
                self.reached = True
                print(f"policy: reached goal (dist {dist:.2f})", flush=True)

        if (idle or self.reached or runtime_decision.status != "execute"):
            self.last_pub = (0.0, 0.0)
        else:
            a = self.args.smooth
            v = a * self.last_pub[0] + (1 - a) * v
            w = a * self.last_pub[1] + (1 - a) * w
            if abs(v) < 0.01:
                v = 0.0
            self.last_pub = (v, w)

        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)
        self.tick_count += 1
        if self.args.verbose and self.tick_count % 10 == 0:
            age = (None if self.latest_image_wall is None
                   else round(now - self.latest_image_wall, 2))
            print(f"policy: cmd v={v:.2f} w={w:.2f} front={front:.2f} img_age={age} "
                  f"stop={self.stop_prob:.2f} status={self.last_runtime_status} "
                  f"reason={self.last_runtime_reason} "
                  f"wp0={None if self.wps is None else self.wps[0].round(2)}",
                  flush=True)

    def feed_watchdog(self):
        if self.args.dry_run:
            return
        now = time.time()
        sim_now = None if self.latest_odom is None else self.latest_odom[0]
        runtime_now = sim_now if sim_now is not None else now
        decision = self.runtime.last_decision
        blocked = (self.instruction is None or self.reached or decision is None
                   or decision.status != "execute")
        stale = (self.last_infer_wall > 0
                 and now - self.last_infer_wall > self.args.stale_s)
        if stale:
            blocked = True
        if not blocked:
            observation = self._runtime_observation()
            if runtime_now > decision.valid_until:
                blocked = True
            else:
                safety = self.runtime.safety.inspect(observation, decision, runtime_now)
                blocked = not safety.allowed
        if blocked:
            v = w = 0.0
        else:
            v, w = self.last_pub
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/vla_qwen/best.pt")
    ap.add_argument("--instruction", default="")
    ap.add_argument("--goal", type=float, nargs=2, default=None)
    ap.add_argument("--topic", default="/cmd_vel")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-v", type=float, default=0.45)
    ap.add_argument("--max-w", type=float, default=0.8)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--cmd-rate", type=float, default=30.0)
    ap.add_argument("--lookahead", type=float, default=0.7)
    ap.add_argument("--stop-dist", type=float, default=0.5)
    ap.add_argument("--stop-prob", type=float, default=0.5)
    ap.add_argument("--stop-hold", type=int, default=3)
    ap.add_argument("--min-range", type=float, default=0.35)
    ap.add_argument("--stale-s", type=float, default=1.0)
    ap.add_argument("--safety-mode", choices=("full", "observe", "off"),
                    default="full", help="V4 SafetyAdapter 模式")
    ap.add_argument("--smooth", type=float, default=0.6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rclpy.init()
    node = QwenPolicy(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
