set -eo pipefail
export TESTS=mission HF_HUB_OFFLINE=1
d=$(cat more)
miniconda3/envs/omnivla/bin/python -u field_server.py >"$d/assisted_service.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until grep -q READY "$d/assisted_service.log";do kill -0 "$pid";sleep 2;done
bash field.sh assisted
