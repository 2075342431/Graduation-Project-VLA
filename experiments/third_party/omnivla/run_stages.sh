set -eo pipefail
d=$(cat pairs)
until [ "$(wc -l < "$d/A/results.jsonl")" -eq 20 ];do sleep 6;done
py=miniconda3/envs/omnivla/bin/python
"$py" make_pairs.py >"$d/labels.log" 2>&1
export HF_HUB_OFFLINE=1
"$py" -u image_server.py > "$d/service.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until grep -q READY "$d/service.log";do kill -0 "$pid"; sleep 1;done
"$py" eval_pairs.py
bash seq.sh base lora dagger
