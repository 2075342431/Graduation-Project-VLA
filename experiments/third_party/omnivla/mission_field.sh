set -eo pipefail
d=$(cat more)
export HF_HUB_OFFLINE=1 TESTS=mission
miniconda3/envs/omnivla/bin/python -u field_server.py >"$d/mission_service.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until grep -q READY "$d/mission_service.log";do kill -0 "$pid";sleep 2;done
bash field.sh cloud
