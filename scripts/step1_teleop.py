"""Step 1: Nova Carter + Warehouse, WASD 遥控, RGB + 深度输出.

运行示例（headless，跑 20 秒自动前进/转向）：
    /workspace/IsaacLab/isaaclab.sh -p scripts/step1_teleop.py \
        --headless --enable_cameras --autodrive --duration 20

交互遥控（在终端里按 w/a/s/d，空格停车，q 退出）：
    /workspace/IsaacLab/isaaclab.sh -p scripts/step1_teleop.py --headless --enable_cameras
"""

import argparse
import json
import os
import select
import sys
import termios
import threading
import time
import tty
from datetime import datetime

from isaaclab.app import AppLauncher

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import configs.step1_config as C

parser = argparse.ArgumentParser(description="Step1 teleop: Nova Carter in warehouse")
parser.add_argument("--duration", type=float, default=0.0, help="运行秒数，0 表示一直跑")
parser.add_argument("--out_dir", type=str, default="", help="输出目录，默认 data/step1_<时间戳>")
parser.add_argument("--autodrive", action="store_true", help="脚本化行驶，用于冒烟测试")
parser.add_argument("--save_every", type=int, default=10, help="每 N 个物理步保存一帧")
parser.add_argument("--no_save", action="store_true", help="不保存图像，只看数值")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # 本脚本必须有相机

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from configs.scene import NovaWarehouseSceneCfg


class Keyboard:
    """终端键盘：无需图形界面，SSH 里也能用。"""

    def __init__(self):
        self._last = {}
        self._stop = False
        self._fd = None
        self._old = None
        self._ok = False

    def start(self):
        if not sys.stdin.isatty():
            print("[warn] stdin 不是终端，键盘遥控不可用（用 --autodrive 或 --duration）")
            return
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self._ok = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if not r:
                continue
            ch = sys.stdin.read(1)
            if ch:
                self._last[ch.lower()] = time.time()
                if ch.lower() == "q":
                    self._stop = True

    def held(self, key):
        t = self._last.get(key)
        return t is not None and (time.time() - t) < C.KEY_TIMEOUT

    @property
    def quit(self):
        return self._stop

    def stop(self):
        self._stop = True
        if self._ok and self._old is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)


def classify_wheels(joint_names):
    lower = [n.lower() for n in joint_names]
    left = [i for i, n in enumerate(lower) if "wheel" in n and "left" in n]
    right = [i for i, n in enumerate(lower) if "wheel" in n and "right" in n]
    if not left or not right:
        wheels = [i for i, n in enumerate(lower) if "wheel" in n]
        left, right = wheels[0::2], wheels[1::2]
    return left, right


def log(msg):
    print(f"[step1] {msg}", flush=True)


def main():
    log("imports done")
    out_dir = args_cli.out_dir or os.path.join(
        PROJECT_ROOT, "data", "step1_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(out_dir, exist_ok=True)

    log("creating SimulationContext")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=C.PHYSICS_DT, device="cuda:0"))
    log("creating InteractiveScene")
    scene = InteractiveScene(NovaWarehouseSceneCfg(num_envs=1, env_spacing=0.0))
    log("scene created, resetting sim")
    sim.reset()
    log("sim reset done")

    robot = scene["robot"]
    camera = scene["camera"]

    joint_names = list(robot.joint_names)
    left_ids, right_ids = classify_wheels(joint_names)
    print(f"[info] joints({len(joint_names)}): {joint_names}")
    print(f"[info] left wheel ids: {left_ids}, right wheel ids: {right_ids}")

    meta = {
        "time": datetime.now().isoformat(),
        "warehouse_usd": C.WAREHOUSE_USD,
        "robot_usd": C.NOVA_CARTER_USD,
        "joint_names": joint_names,
        "left_wheel_ids": left_ids,
        "right_wheel_ids": right_ids,
        "camera": {"width": C.CAM_WIDTH, "height": C.CAM_HEIGHT, "data_types": ["rgb", "distance_to_image_plane"]},
        "physics_dt": C.PHYSICS_DT,
        "app": {k: getattr(args_cli, k) for k in ("headless", "livestream") if hasattr(args_cli, k)},
    }
    with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    kb = Keyboard()
    kb.start()

    num_joints = len(joint_names)
    sim_dt = sim.get_physics_dt()
    t0 = time.perf_counter()
    step = 0
    saved = 0
    pix = 0

    def write_cmd(v, w):
        """v: m/s, w: rad/s -> 左右轮角速度目标"""
        r, L = C.WHEEL_RADIUS, C.WHEEL_BASE
        wl = (v - w * L * 0.5) / r
        wr = (v + w * L * 0.5) / r
        target = torch.zeros(1, num_joints, device=sim.device)
        if left_ids:
            target[0, left_ids] = wl
        if right_ids:
            target[0, right_ids] = wr
        robot.set_joint_velocity_target_index(target=target)

    def autodrive_cmd(t):
        if t < 6.0:
            return 0.45, 0.0
        if t < 8.0:
            return 0.25, 0.7
        if t < 10.0:
            return 0.25, -0.7
        return 0.0, 0.0

    last_report = 0.0
    last_step = 0
    last_pose = None
    rgb = None
    depth = None
    print(f"[info] output -> {out_dir}")

    while simulation_app.is_running():
        t = time.perf_counter() - t0

        if args_cli.autodrive:
            v, w = autodrive_cmd(t)
        elif kb.held("w"):
            v, w = C.MAX_LIN_VEL, 0.0
        elif kb.held("s"):
            v, w = -C.MAX_LIN_VEL, 0.0
        elif kb.held("a"):
            v, w = 0.0, C.MAX_ANG_VEL
        elif kb.held("d"):
            v, w = 0.0, -C.MAX_ANG_VEL
        else:
            v, w = 0.0, 0.0

        write_cmd(v, w)
        scene.write_data_to_sim()
        sim.step(render=True)
        scene.update(sim_dt)
        step += 1

        out = camera.data.output
        if out is not None and "rgb" in out:
            rgb = out["rgb"].torch[0].cpu().numpy()  # (H,W,C) uint8
            depth = out["distance_to_image_plane"].torch[0, :, :, 0].cpu().numpy()

            if step == 1:
                cp = camera.data.pos_w.torch[0].cpu().numpy()
                cq = camera.data.quat_w_ros.torch[0].cpu().numpy()
                log(f"cam world pos={np.round(cp, 3)} quat_ros={np.round(cq, 3)}")
                names = list(robot.data.body_names)
                for i, nm in enumerate(names):
                    if any(k in nm.lower() for k in ("wheel", "chassis", "caster")):
                        bp = robot.data.body_pos_w.torch[0, i].cpu().numpy()
                        log(f"body {nm}: {np.round(bp, 3)}")

            if not args_cli.no_save and step % args_cli.save_every == 0:
                cv2.imwrite(os.path.join(out_dir, f"rgb_{saved:06d}.png"), cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR))
                np.save(os.path.join(out_dir, f"depth_{saved:06d}.npy"), depth)
                d_vis = np.clip(depth, 0.0, 20.0) / 20.0
                d_vis = (255 * (1.0 - d_vis)).astype(np.uint8)
                cv2.imwrite(os.path.join(out_dir, f"depth_{saved:06d}.png"), cv2.applyColorMap(d_vis, cv2.COLORMAP_TURBO))
                saved += 1
                pix = int(np.count_nonzero(depth > 0))

        if t - last_report >= 1.0:
            pose = robot.data.root_pose_w.torch[0].cpu().numpy()
            pos = pose[:3]
            jv = robot.data.joint_vel.torch[0].cpu().numpy()
            lv = robot.data.root_lin_vel_w.torch[0, :2].cpu().numpy()
            wl_act = float(jv[left_ids[0]]) if left_ids else float("nan")
            wr_act = float(jv[right_ids[0]]) if right_ids else float("nan")
            if last_pose is None:
                last_pose = pos
            dt_sim = max((step - last_step) * sim_dt, 1e-6)
            vel = (pos - last_pose) / dt_sim
            rt = dt_sim / max(t - last_report, 1e-6)
            last_pose = pos
            last_step = step
            if depth is None:
                dmin = dmed = dmax = -1.0
            else:
                dmin, dmed, dmax = float(depth.min()), float(np.median(depth)), float(depth.max())
                pix = int(np.count_nonzero(depth > 0))
            print(
                f"[{t:6.2f}s] step={step} cmd=(v={v:.2f}, w={w:.2f}) "
                f"pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) vel~{np.linalg.norm(vel[:2]):.2f}m/s rt={rt:.2f} "
                f"wheel_lr=({wl_act:.2f},{wr_act:.2f})rad/s phys_v=({lv[0]:.2f},{lv[1]:.2f})m/s "
                f"depth min/med/max={dmin:.2f}/{dmed:.2f}/{dmax:.2f} valid_px={pix} saved={saved}"
            )
            last_report = t

        if kb.quit or (args_cli.duration > 0 and t >= args_cli.duration):
            break

        # 尽量按实时速度跑
        sleep = sim_dt - (time.perf_counter() - t0 - t)
        if sleep > 0:
            time.sleep(sleep)

    kb.stop()
    sim.stop()
    simulation_app.close()
    print(f"[done] steps={step} saved={saved} dir={out_dir}")


if __name__ == "__main__":
    main()
