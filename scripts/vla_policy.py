"""Run the trained VLA-lite policy in closed loop inside Isaac Sim.

Subscribes: /camera/color/image_raw, /odom, /scan, /task/instruction, /vla/goal
Publishes:  /cmd_vel  (stop Nav2 or remap it before using this node)

The model predicts 10 local waypoints at 0.5 s spacing. A pure-pursuit target
is selected on that polyline, converted to (v, w), low-pass filtered, and sent
to the bridge. A front-sector lidar check stops the robot before contact.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.data.episode_dataset import IMAGENET_MEAN, IMAGENET_STD, IMG_H, IMG_W  # noqa: E402
from vla.model import VLAWaypointNet  # noqa: E402

GOAL_SCALE = 5.0


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def image_to_rgb(msg):
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if msg.encoding.lower() in ("rgb8", "rgba8"):
        return arr[..., :3].copy()
    return arr[..., :3][..., ::-1].copy()


def preprocess(msg):
    rgb = image_to_rgb(msg)
    rgb = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class VLAPolicy(Node):
    def __init__(self, args):
        super().__init__("vla_policy")
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        self.config = ckpt["config"]
        # 旧 checkpoint 没有 use_goal 字段，按 oracle-goal 版处理；新数据默认 False。
        self.use_goal = bool(self.config.get("use_goal", True))
        self.instructions = list(self.config["instructions"])
        embeds = ckpt["text_embeds"].float()
        self.model = VLAWaypointNet(embeds, num_waypoints=self.config["num_waypoints"],
                                    pretrained=False, use_goal=self.use_goal)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        print(f"policy: loaded {args.ckpt} ({len(self.instructions)} instructions, "
              f"use_goal={self.use_goal})", flush=True)

        self.text_idx = None
        self.latest_odom = None
        self.latest_scan = None
        self.goal = None
        self.prev_odom = None
        self.wps = None
        self.stop_prob = 0.0
        self.last_infer_wall = 0.0
        self.last_infer_sim = 0.0
        self.last_pub = (0.0, 0.0)
        self.reached = False
        self.stop_ticks = 0
        self.instruction_sim = None

        self.create_subscription(Image, "/camera/color/image_raw",
                                 self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            String, "/task/instruction", self.on_instruction,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(PoseStamped, "/vla/goal", self.on_goal, 10)

        self.cmd_pub = self.create_publisher(Twist, args.topic, 10)
        self.create_timer(1.0 / args.rate, self.control_tick)

        if args.instruction:
            self.set_instruction(args.instruction)
        if args.goal:
            if not self.use_goal:
                print("policy: --goal 被忽略（checkpoint 是 goal-free 主方法）；"
                      "需要上界消融请用 --use-goal 训练", flush=True)
            else:
                self.goal = (float(args.goal[0]), float(args.goal[1]))

    # ---------- inputs ----------
    def set_instruction(self, text):
        text = (text or "").strip()
        self.reached = False
        self.stop_ticks = 0
        self.wps = None
        self.last_pub = (0.0, 0.0)
        self.instruction_sim = None if self.latest_odom is None else self.latest_odom[0]
        if not text:
            self.text_idx = None
            print("policy: idle (empty instruction)", flush=True)
            return
        if not self.instructions:
            print("policy: checkpoint has no instructions", flush=True)
            return
        if text in self.instructions:
            self.text_idx = self.instructions.index(text)
            print(f"policy: instruction -> #{self.text_idx} {text!r}", flush=True)
            return
        try:
            from vla.text import embed_instructions
            emb = embed_instructions([text])
            sims = torch.nn.functional.cosine_similarity(
                emb, torch.as_tensor(self.model.text_embeds.cpu()))
            best = int(torch.argmax(sims))
            print(f"policy: WARNING instruction not in training table, using "
                  f"#{best} {self.instructions[best]!r} (cos {sims[best]:.3f})", flush=True)
            self.text_idx = best
        except Exception as e:
            print(f"policy: instruction lookup failed ({e}); using #0", flush=True)
            self.text_idx = 0

    def on_instruction(self, msg):
        self.set_instruction(msg.data)

    def on_goal(self, msg):
        if not self.use_goal:
            print("policy: 收到 /vla/goal 但当前 checkpoint 不使用目标坐标，已忽略",
                  flush=True)
            return
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        self.reached = False
        print(f"policy: goal -> {self.goal}", flush=True)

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
                self.last_infer_wall = 0.0
                self.wps = None
        self.prev_odom = cur
        self.latest_odom = cur

    def on_scan(self, m):
        self.latest_scan = m

    def on_image(self, msg):
        if self.text_idx is None or self.latest_odom is None:
            return
        if self.use_goal and self.goal is None:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        _, x, y, yaw, v, _ = self.latest_odom
        goal = torch.zeros(3, dtype=torch.float32)
        if self.use_goal:
            dx, dy = self.goal[0] - x, self.goal[1] - y
            c, s = math.cos(yaw), math.sin(yaw)
            goal = torch.tensor([(c * dx + s * dy) / GOAL_SCALE,
                                 (-s * dx + c * dy) / GOAL_SCALE,
                                 math.hypot(dx, dy) / GOAL_SCALE],
                                dtype=torch.float32)

        image = preprocess(msg)[None].to(self.device)
        goal = goal[None].to(self.device)
        speed = torch.tensor([[v]], dtype=torch.float32, device=self.device)
        idx = torch.tensor([self.text_idx], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            wp, stop_logit, _ = self.model(image, idx, goal, speed)
        self.wps = wp[0].float().cpu().numpy()
        self.stop_prob = float(torch.sigmoid(stop_logit[0]).item())
        self.last_infer_wall = time.time()
        self.last_infer_sim = t
        if self.args.verbose:
            print(f"policy: infer t={t:.2f} stop={self.stop_prob:.2f} "
                  f"wp0={self.wps[0].round(2)}", flush=True)

    # ---------- control ----------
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

    def _waypoint_cmd(self):
        if self.wps is None or len(self.wps) == 0:
            return 0.0, 0.0
        pts = np.vstack([[0.0, 0.0], self.wps])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        target = self.args.lookahead
        if cum[-1] <= target:
            tx, ty = pts[-1]
        else:
            j = int(np.searchsorted(cum, target))
            a = (target - cum[j - 1]) / max(cum[j] - cum[j - 1], 1e-6)
            tx, ty = pts[j - 1] + a * (pts[j] - pts[j - 1])
        ld = max(math.hypot(tx, ty), 1e-3)
        alpha = math.atan2(ty, tx)

        v = min(self.args.max_v, max(0.0, self.wps[0, 0] / 0.5))
        dist = self._goal_dist()
        if self.use_goal and dist is not None and dist < 1.2:
            v = min(v, max(0.06, 0.45 * dist))
        elif not self.use_goal and self.stop_prob > 0.2:
            # 没有目标坐标时，用 stop 头提前减速，避免冲过停靠点
            v = min(v, max(0.0, 0.5 * (1.0 - self.stop_prob)))
        if v < 0.05:
            # Predicted path is nearly stationary: rotate toward the lookahead
            # point, otherwise creep forward instead of freezing far away.
            if abs(alpha) > 0.4:
                return 0.0, max(-0.6, min(0.6, 0.8 * alpha))
            if dist is None or dist > 1.0:
                v = 0.08
        w = 2.0 * v * math.sin(alpha) / ld
        w = max(-self.args.max_w, min(self.args.max_w, w))
        return v, w

    def control_tick(self):
        if self.args.dry_run:
            return
        now = time.time()
        stale = now - self.last_infer_wall > self.args.stale_s
        dist = self._goal_dist()
        front = self._front_min_range()
        sim_now = None if self.latest_odom is None else self.latest_odom[0]
        if self.instruction_sim is None and sim_now is not None:
            self.instruction_sim = sim_now

        # 主方法用 stop 头停车；oracle-goal 旧 checkpoint 才用目标距离停车。
        if not self.use_goal and self.text_idx is not None:
            warm = (sim_now is not None and self.instruction_sim is not None
                    and sim_now - self.instruction_sim >= 0.5)
            if warm and self.stop_prob >= self.args.stop_prob:
                self.stop_ticks += 1
            else:
                self.stop_ticks = 0
            if self.stop_ticks >= self.args.stop_hold:
                self.reached = True
                print(f"policy: stopped by stop head (p={self.stop_prob:.2f}, "
                      f"sim={sim_now:.1f})", flush=True)

        v = w = 0.0
        idle = self.text_idx is None
        hard_stop = idle or stale or self.reached or front < self.args.min_range
        if not hard_stop:
            v, w = self._waypoint_cmd()
            if (self.use_goal and dist is not None
                    and dist < self.args.stop_dist):
                v = w = 0.0
                self.reached = True
                print(f"policy: reached goal (dist {dist:.2f}, "
                      f"stop_prob {self.stop_prob:.2f})", flush=True)

        if idle or self.reached or stale or front < self.args.min_range:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/vla_bc/best.pt")
    ap.add_argument("--instruction", default="")
    ap.add_argument("--goal", type=float, nargs=2, default=None)
    ap.add_argument("--topic", default="/cmd_vel")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-v", type=float, default=0.45)
    ap.add_argument("--max-w", type=float, default=0.8)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--lookahead", type=float, default=0.7)
    ap.add_argument("--stop-dist", type=float, default=0.5,
                    help="oracle-goal checkpoint 的到点停车距离")
    ap.add_argument("--stop-prob", type=float, default=0.5,
                    help="goal-free 主方法：stop 头概率阈值")
    ap.add_argument("--stop-hold", type=int, default=3,
                    help="stop 头连续超过阈值的控制周期数")
    ap.add_argument("--min-range", type=float, default=0.35)
    ap.add_argument("--stale-s", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rclpy.init()
    node = VLAPolicy(args)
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
