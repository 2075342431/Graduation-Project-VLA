#!/bin/bash
set -eo pipefail
umask 022
export OUT="$(cd "$(dirname "$0")" && pwd)"
cd /workspace/nav-platform
exec 9>"$OUT/lock"
flock -n 9
source /isaac-sim/setup_ros_env.sh
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 FASTDDS_BUILTIN_TRANSPORTS=UDPv4 OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$OUT:$PWD:$PWD/scripts:/isaac-sim/exts/isaacsim.ros2.core/jazzy/rclpy:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export BASE="$PWD/data/qa/v8_multilayout_bc_vs_correction_nt4d5xu5"
mkdir -p "$OUT"/{episodes,pending}
python3 "$OUT/prepare.py"
for L in A B; do
 export L
 test "$L" != B || test -f "$OUT/pilot.ok"
 count=$(find "$OUT/episodes" -name "$L*.h5" |wc -l)
 if [[ "$L:$count" == A:160 || "$L:$count" == B:40 ]]; then continue; fi
 test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -1)" -gt 10000
 scene=$(readlink -f "$BASE/$L/scene_input/sim_scene")
 sha256sum "$BASE/$L/scene_input/colliders.json" "$scene"/{metadata.json,scene.usd,tasks.json} scripts/{collect_episodes,step2_ros2_bridge,ranger_cameras}.py vla/data/*contract.py configs/{scene_orchard,step1_config,step2_config,step5_config}.py > "$OUT/$L.inputs"
 (cd "$OUT"; /workspace/IsaacLab/isaaclab.sh -p "$OUT/bridge.py" --robot ranger --headless --headless-sparse-camera --lidar-3d --four-cameras --scene-dir "$scene")
 test "$(find "$OUT/episodes" -name "$L*.h5" |wc -l)" == "$([ "$L" = A ] && echo 160 || echo 40)"
done
