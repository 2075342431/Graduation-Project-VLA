#!/usr/bin/env bash
set -euo pipefail
cd /workspace/nav-platform/data/omnivla
case "${1:-}" in
  all) modes=(assisted pure_vlm collaborative) ;;
  assisted|pure_vlm|collaborative) modes=("$1") ;;
  *) echo "Usage: bash run_v3.sh assisted|pure_vlm|collaborative|all"; exit 2 ;;
esac
if [[ $1 != pure_vlm ]]; then : "${DEEPSEEK_API_KEY:?missing DeepSeek credential}"; fi
if [[ $1 == pure_vlm || $1 == all ]]; then : "${ASTRA_API_KEY:?missing Astra credential}"; fi
if [[ -n ${V3_RESUME:-} && $1 != pure_vlm ]]; then
    echo "V3_RESUME requires pure_vlm" >&2
    exit 2
fi
export HF_HUB_OFFLINE=1 OMNI_KIT_ACCEPT_EULA=YES ROS_DOMAIN_ID=216
export V3_SAFETY_MODE="${V3_SAFETY_MODE:-full}"
case "$V3_SAFETY_MODE" in full|observe|off) ;; *) echo "V3_SAFETY_MODE must be full, observe, or off" >&2; exit 2 ;; esac
root=/workspace/nav-platform
batch=$(mktemp -d "$root/data/qa/v3_XXXXXXXX")
echo "$batch"
base="$PWD"
sed "s@str(home/'image.sock')@os.environ['V3_SOCKET']@" reloc.py >"$batch/v3_reloc.py"
(cd "$root" && python3 data/omnivla/v3_bridge.py "$batch")
sha256sum "$(cat turnout)/chosen.pt" "$(cat more)/field/"* >"$batch/frozen.sha256"
if [[ -n ${V3_RESUME:-} ]]; then
    cmp "$batch/frozen.sha256" "$V3_RESUME/../frozen.sha256"
fi
run_case() (
    export V3_MODE=$1
    if [[ $1 == pure_vlm ]]; then unset DEEPSEEK_API_KEY; else unset ASTRA_API_KEY; fi
    sha256sum --quiet -c "$batch/frozen.sha256"
    trial="$batch/$1"
    mkdir "$trial"
    export V3_SOCKET="$trial/model.sock"
    env -u ASTRA_API_KEY -u DEEPSEEK_API_KEY miniconda3/envs/omnivla/bin/python -u v3_service.py >"$trial/service.log" 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    until grep -q V3_READY "$trial/service.log"; do
        kill -0 "$pid"
        sleep 2
    done
    export PYTHONPATH="$batch:$base:$root/scripts:$root"
    bash "$batch/launch.sh" --robot ranger --headless --headless-sparse-camera --lidar-3d --four-cameras --duration 865 \
        --scene-dir "$root/data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene" --omni-out "$trial" >"$trial/run.log" 2>&1
    grep RESULT "$trial/run.log"
)
for mode in "${modes[@]}"; do run_case "$mode"; done
