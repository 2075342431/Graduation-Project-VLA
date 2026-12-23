#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
python3 scripts/research/v2/install.py
source /isaac-sim/setup_ros_env.sh
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4 OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
exec /workspace/IsaacLab/isaaclab.sh -p "$PWD/scripts/v2_capture_bridge.py" --robot ranger --headless --headless-sparse-camera --scene-dir "$PWD/data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene" "$@"
