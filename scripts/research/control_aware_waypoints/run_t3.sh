#!/usr/bin/env bash
set -eo pipefail
out=$1
layout=$2
source /isaac-sim/setup_ros_env.sh
export ROS_DOMAIN_ID=162 FASTDDS_BUILTIN_TRANSPORTS=UDPv4 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/scripts:$PWD:/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
while [[ ! -e "$out/train_t3.exit" ]]; do sleep 3; done
test "$(cat "$out/train_t3.exit")" -eq 0
setsid scripts/step2_run.sh --robot ranger --headless --duration 600 --layout "configs/scenes/$layout.json" \
    --lighting noon --monitor-layout-contacts >"$out/$layout.bridge.log" 2>&1 &
bridge=$!
cleanup() {
    code=$?
    kill -TERM -- "-$bridge" 2>/dev/null || true
    printf '%s\n' "$code" >"$out/$layout.exit"
}
trap cleanup EXIT
for _ in {1..60}; do
    if rg -q '^\[  1\.00s\]' "$out/$layout.bridge.log"; then break; fi
    kill -0 "$bridge"
    sleep 2
done
rg -q '^\[  1\.00s\]' "$out/$layout.bridge.log"
/isaac-sim/python.sh "$out/eval_t3.py" "$out" "$layout"
