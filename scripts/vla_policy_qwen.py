"""Closed-loop VLA policy using frozen Qwen3-VL features + a small action head.

Subscribes: /camera/color/image_raw, /odom, /scan, /task/instruction, /vla/goal
Publishes:  /cmd_vel  (stop Nav2 or remap it before using this node)

The VLM runs at the control rate (default 10 Hz), not at camera rate. Image
callbacks only keep the latest frame. A pure-pursuit controller turns the
predicted 10 local waypoints into (v, w); the front lidar sector is a hard stop.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import importlib.metadata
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
from std_srvs.srv import Trigger

from episode_start import POLICY_IDLE, POLICY_SAFETY_STOP, RESET_APPLIED, stamp_s

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.backbones.qwen3vl import Qwen3VLBackbone  # noqa: E402
from vla.data.artifacts import file_sha256, model_identity, verify_checkpoint, verify_fields
from vla.data.lidar_features import LIDAR_DIM, scan_geometry  # noqa: E402
from vla.model_qwen import (  # noqa: E402
    QwenFusionHead, QwenGeomFusionHead, QwenSpatialHead, QwenVLAHead)

GOAL_SCALE = 5.0


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def image_to_pil(msg):
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if msg.encoding.lower() in ("rgb8", "rgba8"):
        rgb = arr[..., :3]
    else:
        rgb = arr[..., :3][..., ::-1]
    return Image.fromarray(np.ascontiguousarray(rgb))


def waypoint_lookahead(waypoints, distance):
    """Return the interpolated point, zero-origin route index, and arc length."""
    points = np.vstack([[0.0, 0.0], waypoints])
    arc = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if arc[-1] <= distance:
        return points[-1], float(len(waypoints)), float(arc[-1])
    j = int(np.searchsorted(arc, distance))
    alpha = (distance - arc[j - 1]) / max(arc[j] - arc[j - 1], 1e-6)
    return points[j - 1] + alpha * (points[j] - points[j - 1]), float(j - 1 + alpha), float(distance)


class QwenPolicy(Node):
    def __init__(self, args):
        super().__init__("vla_policy_qwen")
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        self.use_goal = False
        self.backbone = None
        self.model = None
        self.artifact = {"mode": "rule_only"}
        if args.no_vla:
            # 纯规则消融：不加载 VLM，避免任何隐式贡献；固定前进 + 雷达纠偏。
            print(f"policy: rule-only (v={args.rule_v:.2f}, row_follow={args.row_follow}, "
                  f"stop_travel={args.stop_travel:.1f})", flush=True)
        else:
            ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
            allow_legacy = getattr(args, "legacy_artifacts", False)
            verify_checkpoint(ckpt, allow_legacy)
            provenance = ckpt.get("provenance")
            self.artifact = {"mode": "vla", "checkpoint_sha256": file_sha256(args.ckpt),
                             "manifest_sha256": provenance["manifest_sha256"] if provenance else None,
                             "legacy": not provenance or provenance["manifest"].get("legacy_artifacts", False)}
            self.config = ckpt["config"]
            bb = self.config["backbone"]
            self.use_goal = bool(self.config.get("use_goal", False))
            arch = self.config.get("arch", "mlp")
            if args.agri_observations and (self.use_goal or arch not in ("mlp", "spatial")):
                raise ValueError("AgriGen 主实验需要目标坐标关闭且无雷达特征的 checkpoint")
            self.backbone = Qwen3VLBackbone(
                model_path=bb["model"], max_edge=bb.get("max_edge", 448),
                pooling=bb.get("pooling", "last_token"),
                pool_grid=int(bb.get("pool_grid", 8)), device=self.device,
                revision=bb.get("revision"), attn=bb.get("attn", "sdpa"),
            )
            strict = bool(provenance)
            observed = {"feature_dim": self.backbone.feature_dim,
                        "num_tokens": self.backbone.num_tokens}
            verify_fields(bb, observed, "checkpoint 主干", legacy=not strict)
            if strict or "model_sha256" in bb:
                verify_fields(bb, {"model_sha256": model_identity(bb["model"], bb.get("revision")),
                                   "transformers": importlib.metadata.version("transformers")},
                              "checkpoint 编码器", legacy=not strict)
            verify_fields(self.config, {"num_tokens": self.backbone.num_tokens},
                          "checkpoint 动作头", legacy=not strict)
            if arch not in ("mlp", "spatial", "fusion", "geomfusion"):
                raise ValueError(f"未知 checkpoint 动作头 {arch}")
            if arch in ("fusion", "geomfusion"):
                head_cls = (QwenGeomFusionHead if arch == "geomfusion"
                            else QwenFusionHead)
                self.model = head_cls(
                    feature_dim=int(bb["feature_dim"]),
                    num_waypoints=int(self.config["num_waypoints"]),
                    num_tokens=int(self.config.get("num_tokens",
                                                   self.backbone.num_tokens)),
                    pool_grid=int(bb.get("pool_grid", 8)),
                    use_goal=self.use_goal,
                    lidar_dim=int(self.config.get("lidar_dim", LIDAR_DIM)),
                )
            elif arch == "spatial":
                self.model = QwenSpatialHead(
                    feature_dim=int(bb["feature_dim"]),
                    num_waypoints=int(self.config["num_waypoints"]),
                    num_tokens=int(self.config.get("num_tokens",
                                                   self.backbone.num_tokens)),
                    pool_grid=int(bb.get("pool_grid", 8)),
                    use_goal=self.use_goal,
                )
            else:
                self.model = QwenVLAHead(
                    feature_dim=int(bb["feature_dim"]),
                    num_waypoints=int(self.config["num_waypoints"]),
                    use_goal=self.use_goal,
                )
            missing, unexpected = self.model.load_state_dict(ckpt["state_dict"], strict=False)
            optional = {"cte_head.weight", "cte_head.bias"} if (
                not strict and allow_legacy and arch == "mlp" and not args.vision_cte) else set()
            if set(missing) - optional or unexpected:
                raise ValueError(f"checkpoint 权重冲突: missing={missing}, unexpected={unexpected}")
            self.model.to(self.device).eval()
            print(f"policy: loaded {args.ckpt} (VLM max_edge={bb.get('max_edge')}, "
                  f"feature_dim={bb['feature_dim']}, arch={self.config.get('arch', 'mlp')}, "
                  f"tokens={self.backbone.num_tokens}, use_goal={self.use_goal})", flush=True)

        self.instruction = None
        self.latest_odom = None
        self.latest_scan = None
        self.latest_image = None
        self.latest_image_stamp = None
        self.latest_image_wall = None
        self.last_image_stamp = None
        self.goal = None
        self.prev_odom = None
        self.wps = None
        self.stop_prob = 0.0
        self.cte_pred = 0.0
        self.head_pred = 0.0
        self.last_infer_wall = 0.0
        self.reached = False
        self.stop_ticks = 0
        self.instruction_sim = None
        self.last_pub = (0.0, 0.0)
        self.infer_ms = []
        self.tick_count = 0
        self.start_xy = None
        self.travel = 0.0
        self._last_stop_why = None
        self.observe_after = -math.inf
        self.confirmed_episode = False
        self.episode_token = None
        self.safety_reported = False

        self.create_subscription(RosImage, "/camera/color/image_raw",
                                 self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            String, "/task/instruction", self.on_instruction,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        if not args.agri_observations:
            self.create_subscription(PoseStamped, "/vla/goal", self.on_goal, 10)
        self.cmd_pub = self.create_publisher(Twist, args.topic, 10)
        self.safety_pub = self.create_publisher(String, POLICY_SAFETY_STOP, 10)
        self.create_service(Trigger, POLICY_IDLE, self.idle_for_episode)
        self.create_subscription(String, RESET_APPLIED, self.on_episode_reset, 10)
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

    def clear_history(self):
        self.wps = None
        self.stop_prob = self.cte_pred = self.head_pred = 0.0
        self.last_infer_wall = 0.0
        self.stop_ticks = 0
        self.reached = False
        self.prev_odom = self.latest_odom = None
        self.latest_image = self.latest_scan = None
        self.latest_image_stamp = self.latest_image_wall = self.last_image_stamp = None
        self.instruction_sim = self.start_xy = None
        self.travel = 0.0
        self.last_pub = (0.0, 0.0)

    def idle_for_episode(self, _request, response):
        self.confirmed_episode = True
        self.episode_token = None
        self.safety_reported = False
        self.set_instruction("")
        self.goal = None
        self.clear_history()
        if not self.args.dry_run:
            self.cmd_pub.publish(Twist())
        response.success = True
        response.message = json.dumps(self.artifact)
        return response

    def on_episode_reset(self, message):
        reset = json.loads(message.data)
        self.observe_after = float(reset["stamp"])
        self.episode_token = reset["token"]
        self.safety_reported = False
        self.clear_history()

    def set_instruction(self, text):
        text = (text or "").strip()
        self.instruction = text or None
        self.reached = False
        self.stop_ticks = 0
        self.wps = None
        self.last_pub = (0.0, 0.0)
        self.last_image_stamp = None
        self.instruction_sim = None if self.latest_odom is None else self.latest_odom[0]
        self.start_xy = (None if self.latest_odom is None
                         else (self.latest_odom[1], self.latest_odom[2]))
        self.travel = 0.0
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
        if t <= self.observe_after:
            return
        cur = (t, p.x, p.y, yaw_from_quat(q), m.twist.twist.linear.x,
               m.twist.twist.angular.z)
        if self.prev_odom is not None:
            dt = cur[0] - self.prev_odom[0]
            jump = math.hypot(cur[1] - self.prev_odom[1], cur[2] - self.prev_odom[2])
            if dt < -1e-3 or jump > 1.5:
                if self.args.verbose:
                    print(f"policy: odom jump reset dt={dt:.3f} jump={jump:.2f}",
                          flush=True)
                self.reached = False
                self.stop_ticks = 0
                self.last_pub = (0.0, 0.0)
                self.wps = None
                self.last_image_stamp = None
                self.start_xy = (cur[1], cur[2])
                self.travel = 0.0
        if self.start_xy is not None:
            self.travel = math.hypot(cur[1] - self.start_xy[0],
                                     cur[2] - self.start_xy[1])
        self.prev_odom = cur
        self.latest_odom = cur

    def on_scan(self, m):
        if stamp_s(m) > self.observe_after:
            self.latest_scan = m

    def on_image(self, msg):
        if stamp_s(msg) <= self.observe_after:
            return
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

    def _lidar_tensor(self):
        if self.latest_scan is None:
            return torch.zeros(LIDAR_DIM, dtype=torch.float32)
        s = self.latest_scan
        feat = scan_geometry(s.ranges, s.angle_min, s.angle_increment)
        return torch.from_numpy(feat)

    def _infer(self):
        if self.args.no_vla:
            return False
        if self.latest_image is None or self.instruction is None or self.latest_odom is None:
            return False
        stamp = self.latest_image_stamp
        if stamp is not None and stamp == self.last_image_stamp:
            return False
        _, x, y, yaw, v, _ = self.latest_odom
        t0 = time.time()
        feature = self.backbone.encode(image_to_pil(self.latest_image), self.instruction)
        goal = self._goal_tensor(x, y, yaw)[None].to(self.device) if self.use_goal else None
        with torch.inference_mode():
            kw = {}
            if self.config.get("arch", "mlp") in ("fusion", "geomfusion"):
                kw["lidar"] = self._lidar_tensor()[None].to(self.device)
            aux = self.model(
                feature[None].to(self.device), goal,
                torch.tensor([[v]], dtype=torch.float32, device=self.device),
                return_aux=self.args.vision_cte, **kw)
        wp, stop_logit = aux[0], aux[1]
        self.wps = wp[0].float().cpu().numpy()
        self.stop_prob = float(torch.sigmoid(stop_logit[0]).item())
        if self.args.vision_cte and len(aux) > 4:
            self.cte_pred = float(aux[3][0])
            self.head_pred = float(aux[4][0])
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

    def _row_error(self):
        """拟合近侧垄背内沿，返回 (横向误差 m, 航向误差 rad)，无效时 None。"""
        if self.latest_scan is None:
            return None
        s = self.latest_scan
        r = np.asarray(s.ranges, dtype=np.float32)
        if r.size < 30:
            return None
        ang = s.angle_min + np.arange(r.size) * s.angle_increment
        m = np.isfinite(r) & (r > 0.15) & (r < 10.0)
        x = r[m] * np.cos(ang[m])
        y = r[m] * np.sin(ang[m])
        # 近侧垄背在右前方（机器人坐标系 y<0），只看 8 m 内避免远处作物干扰
        k = (y < -0.5) & (y > -3.0) & (x > -2.0) & (x < 8.0)
        if int(k.sum()) < 15:
            return None
        X, Y = x[k], y[k]
        a, b = np.polyfit(X, Y, 1)
        for _ in range(2):
            res = np.abs(Y - (a * X + b))
            keep = res < max(0.08, 3.0 * float(np.median(res)))
            if int(keep.sum()) < 12:
                return None
            a, b = np.polyfit(X[keep], Y[keep], 1)
        res = np.abs(Y[keep] - (a * X[keep] + b))
        if float(np.median(res)) > 0.15:
            return None
        dist = abs(float(b) / math.hypot(1.0, a))
        e_y = dist - self.args.row_gap
        e_th = -math.atan(a)
        if abs(e_y) > 1.0 or abs(e_th) > 0.6:
            return None
        return e_y, e_th

    def _waypoint_cmd(self):
        if self.wps is None or len(self.wps) == 0:
            return 0.0, 0.0
        (tx, ty), _, _ = waypoint_lookahead(self.wps, self.args.lookahead)
        ld = max(math.hypot(tx, ty), 1e-3)
        alpha = math.atan2(ty, tx)

        v = min(self.args.max_v, max(0.0, self.wps[0, 0] / 0.5))
        dist = self._goal_dist()
        if self.use_goal and dist is not None and dist < 1.2:
            v = min(v, max(0.06, 0.45 * dist))
        elif not self.use_goal and self.stop_prob > 0.2:
            v = min(v, max(0.0, 0.5 * (1.0 - self.stop_prob)))
        if v < 0.05:
            if abs(alpha) > 0.4:
                return 0.0, max(-0.6, min(0.6, 0.8 * alpha))
            if dist is None or dist > 1.0:
                v = 0.08
        w = 2.0 * v * math.sin(alpha) / ld
        w = max(-self.args.max_w, min(self.args.max_w, w))
        return v, w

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

        idle = self.instruction is None or (self.confirmed_episode and
                any(sample is None for sample in (self.latest_odom, self.latest_image, self.latest_scan)))
        # 推理先于 stale 判断：否则任何一次 >1s 的暂停都会把 stale 永久锁死，
        # 之后再也不会尝试推理。stale 只用于抑制输出，不阻塞恢复。
        if not (idle or self.reached or front < self.args.min_range):
            self._infer()
        stale = self.last_infer_wall > 0 and now - self.last_infer_wall > self.args.stale_s
        hard_stop = idle or stale or self.reached or front < self.args.min_range
        if (not idle and self.episode_token and not self.safety_reported
                and front < self.args.min_range):
            self.safety_pub.publish(String(data=json.dumps({"token": self.episode_token,
                                                           "front_m": front, "stamp": sim_now})))
            self.safety_reported = True
        if self.args.verbose:
            why = "+".join(n for n, c in (("idle", idle), ("stale", stale),
                                          ("reached", self.reached),
                                          ("front", front < self.args.min_range)) if c)
            if why != self._last_stop_why:
                print(f"policy: hard_stop -> {why or 'none'}", flush=True)
                self._last_stop_why = why
        v = w = 0.0
        if not hard_stop:
            if self.args.no_vla:
                v, w = min(self.args.rule_v, self.args.max_v), 0.0
            else:
                v, w = self._waypoint_cmd()
                if (self.args.cruise_v > 0 and self.stop_prob < self.args.stop_prob):
                    v = max(v, min(self.args.cruise_v, self.args.max_v))
            if self.args.vision_cte:
                w_corr = -(self.args.row_gain_y * self.cte_pred
                           + self.args.row_gain_heading * self.head_pred)
                w = max(-self.args.max_w, min(self.args.max_w, w + w_corr))
            if self.args.row_follow:
                err = self._row_error()
                if err is not None:
                    e_y, e_th = err
                    w_corr = -(self.args.row_gain_y * e_y
                               + self.args.row_gain_heading * e_th)
                    w = max(-self.args.max_w, min(self.args.max_w, w + w_corr))
            dist = self._goal_dist()
            if (self.use_goal and dist is not None
                    and dist < self.args.stop_dist):
                v = w = 0.0
                self.reached = True
                print(f"policy: reached goal (dist {dist:.2f})", flush=True)
            if (self.args.stop_travel > 0
                    and self.travel >= self.args.stop_travel):
                v = w = 0.0
                self.reached = True
                print(f"policy: stopped by travel geofence "
                      f"({self.travel:.2f} m)", flush=True)

        v_raw = v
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
        self.tick_count += 1
        if self.args.verbose and self.tick_count % 10 == 0:
            img_age = (None if self.latest_image_wall is None
                       else round(now - self.latest_image_wall, 2))
            infer_age = (None if self.last_infer_wall <= 0
                         else round(now - self.last_infer_wall, 2))
            print(f"policy: cmd v={v:.2f} w={w:.2f} front={front:.2f} img_age={img_age} "
                  f"infer_age={infer_age} vt={v_raw:.2f} stop={self.stop_prob:.2f} "
                  f"wp0={None if self.wps is None else self.wps[0].round(2)}", flush=True)

    def feed_watchdog(self):
        if self.args.dry_run:
            return
        now = time.time()
        stale = self.last_infer_wall > 0 and now - self.last_infer_wall > self.args.stale_s
        front = self._front_min_range()
        if (self.instruction is None or self.reached or stale
                or front < self.args.min_range):
            v = w = 0.0
        else:
            v, w = self.last_pub
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-artifacts", action="store_true", help="显式运行旧 checkpoint")
    ap.add_argument("--ckpt", default="runs/vla_qwen/best.pt")
    ap.add_argument("--instruction", default="")
    ap.add_argument("--goal", type=float, nargs=2, default=None)
    ap.add_argument("--agri-observations", action="store_true",
                    help="AgriGen 主实验仅使用 RGB、语言和车速，保留独立雷达安全停车")
    ap.add_argument("--topic", default="/cmd_vel")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-vla", action="store_true",
                    help="纯规则消融：不加载 VLM/checkpoint，固定线速度 + 雷达纠偏")
    ap.add_argument("--rule-v", type=float, default=0.4,
                    help="--no-vla 时的固定线速度 m/s")
    ap.add_argument("--vision-cte", action="store_true",
                    help="实验性：用辅助头预测的 CTE/heading 修正转向；"
                         "|CTE|>0.3 m 外推失效，闭环易发散，勿部署")
    ap.add_argument("--row-follow", action="store_true",
                    help="用 /scan 拟合近侧垄背做横向/航向修正")
    ap.add_argument("--row-gap", type=float, default=1.388,
                    help="车中心到可见垄背内沿的标称距离 m")
    ap.add_argument("--row-gain-y", type=float, default=1.5)
    ap.add_argument("--row-gain-heading", type=float, default=1.0)
    ap.add_argument("--stop-travel", type=float, default=0.0,
                    help="离指令起点的直线位移超过该值即停车（地头 geofence），0=关闭")
    ap.add_argument("--cruise-v", type=float, default=0.0,
                    help="最低巡航线速度 m/s（仅用于抑制模型低速抖动），0=关闭")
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
    ap.add_argument("--smooth", type=float, default=0.6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.agri_observations and (args.goal or args.row_follow or args.stop_travel
                                   or args.cruise_v or args.no_vla):
        ap.error("--agri-observations 不能与目标坐标、雷达跟行、规则停车或巡航覆盖同时启用")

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
