#!/usr/bin/env bash
set -e -o pipefail
umask 022
out=$(realpath "$(dirname "$0")")
cd /workspace/nav-platform
export DEEPSEEK_VISION_MODEL=deepseek-flash
export OPENBLAS_NUM_THREADS=1
source /isaac-sim/setup_ros_env.sh
export ROS_DOMAIN_ID=225 FASTDDS_BUILTIN_TRANSPORTS=UDPv4 OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$PWD:/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
setsid env -u DEEPSEEK_API_KEY bash scripts/step2_run.sh --robot ranger --headless --headless-sparse-camera --lidar-3d --scene-dir data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene > "$out/bridge.log" 2>&1 &
bridge=$!
trap 'kill -TERM -- "-$bridge" 2>/dev/null || true' EXIT
for ((i=0;i<125;i++)); do
 grep -q ' pos=' "$out/bridge.log" && break
 kill -0 "$bridge"
 sleep 2
done
grep -q ' pos=' "$out/bridge.log"
bank="$PWD/data/qa/v8_a_north_turn_recovery_j8_mcezo/observation_memory/v8-garage-8de08ca083110dfe.npz"
while read -r name arm offset yaw; do
    test -s "$out/$name/metrics.json" && continue
    export TRIAL=$name
    opts=()
    case "$arm" in
       memory) opts+=(--p2-memory "$bank");;
       cloud) opts+=(--p2-cloud-bank "$bank");;
       both|fork) opts+=(--p2-memory "$bank" --p2-cloud-bank "$bank");;
    esac
    if [[ $name == A_rev ]]; then opts+=(--instruction "车库出发，先巡第2行再巡第1行，然后开到北侧谷仓停稳。"); else opts+=(--instruction "从车库出来，按顺序检查一号、二号果行，然后停在东南分拣仓。"); fi
    echo "START $name"
    bash "$out/run.sh" "$name" "$out/checkpoint.json" .34 --coverage-half-width .75 --offset "$offset" --yaw-deg "$yaw" --driving-prompt '从车库出发，巡检一轮，最后到北侧谷仓停稳。' "${opts[@]}"
    python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print("DONE",sys.argv[2],s["status"],s["active_sim_s"],s["final_distance_m"])' "$out/$name/metrics.json" "$name"
done < <(python3 -c 'import json,sys; [print(r["id"],r["arm"],r["offset"],r["yaw"]) for r in json.load(open(sys.argv[1]))]' "$out/matrix.json")
echo COMPLETE
/isaac-sim/python.sh "$out/pack_replay.py" $(python3 -c 'import json,sys;print(*[r["id"] for r in json.load(open(sys.argv[1]))])' "$out/matrix.json")