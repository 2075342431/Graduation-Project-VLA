#!/usr/bin/env bash
# 批量评测 VLA 策略（需要桥接 + 已启动 scripts/vla_policy_qwen.sh；Nav2 不要发 /cmd_vel）
set -eo pipefail
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
export PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
cd "$(dirname "$0")/.."
exec /isaac-sim/python.sh "$(dirname "$0")/eval_vla.py" "$@"
