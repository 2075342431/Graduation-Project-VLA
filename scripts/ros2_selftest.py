"""自检：Isaac Sim 自带 ROS 2 (Jazzy) 库是否能在 app 内直接使用。"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args([])
args_cli.headless = True
args_cli.enable_cameras = False
app = AppLauncher(args_cli).app

import omni.kit.app

em = omni.kit.app.get_app().get_extension_manager()
em.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)

for k in ("ROS_DISTRO", "RMW_IMPLEMENTATION", "AMENT_PREFIX_PATH", "LD_LIBRARY_PATH", "PYTHONPATH"):
    print(f"[env] {k}={os.environ.get(k)}")

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

print("[ok] rclpy:", rclpy.__file__)
rclpy.init()
node = Node("ros2_selftest")
pub = node.create_publisher(String, "/selftest", 10)
node.create_timer(0.1, lambda: pub.publish(String(data="hello")))
print("[ok] node created, spinning 1s")
import time

t0 = time.time()
while time.time() - t0 < 1.0:
    rclpy.spin_once(node, timeout_sec=0.05)
print("[ok] self-test done")
node.destroy_node()
rclpy.shutdown()
app.close()
