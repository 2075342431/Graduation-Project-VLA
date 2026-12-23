#!/bin/bash
set -eo pipefail
cd /workspace/nav-platform
python3 scripts/research/v2/install21.py
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4 OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
scene=data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene
if [ "$1" = B ];then scene=data/qa/v8_multilayout_bc_vs_correction_nt4d5xu5/B/scene_input/sim_scene;fi
exec /workspace/IsaacLab/isaaclab.sh -p "$PWD/scripts/v21_bridge.py" --robot ranger --headless --headless-sparse-camera --four-cameras --lidar-3d --scene-dir "$PWD/$scene" --out21 "$2/$1"
