#!/usr/bin/env bash
set -eo pipefail
cd /workspace/nav-platform
source /isaac-sim/setup_ros_env.sh
export ROS_DOMAIN_ID=225 FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export PYTHONPATH="/workspace/nav-platform:/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
root=$(dirname "$0")
trial="$root/$1"
mkdir "$trial"
cp "$2" "$trial/checkpoint.json"
weights=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["path"])' "$trial/checkpoint.json")
setsid env -u DEEPSEEK_API_KEY /isaac-sim/python.sh scripts/vla_policy_qwen.py --ckpt "$weights" \
  --topic /v8/headland_policy_cmd --max-v .42 --max-w .50 --rate 4 \
  --min-range .50 --stop-dist "$3" --waypoint-trace "$trial/predictions.jsonl" \
  > "$trial/policy.log" 2>&1 &
policy=$!
cleanup() {
  kill -TERM -- "-$policy" 2>/dev/null || true
  wait "$policy" 2>/dev/null || true
}
trap cleanup EXIT
for ((i=0;i<85;i++)); do
  grep -q 'policy: loaded' "$trial/policy.log" && break
  kill -0 "$policy"
  sleep 2
done
grep -q 'policy: loaded' "$trial/policy.log"
/isaac-sim/python.sh "$root/probe_full.py" --driver policy --order row1_south_northbarn \
  --out "$trial" --checkpoint-info "$trial/checkpoint.json" --colliders "$root/baseline_colliders.json" --correction-trace "$trial/predictions.jsonl" --offset .12 --yaw-deg -3 "${@:4}" \
  > "$trial/run.log" 2>&1
