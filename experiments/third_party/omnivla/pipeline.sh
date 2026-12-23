set -e
cd /workspace/nav-platform/data/omnivla
d=$(cat experts)
while true; do
    n=$(wc -l < "$d/A/results.jsonl")
    for ((i=0;i<n;i++));do
        p=$(printf '%s/A/A%03d' "$d" "$i")
        if [ ! -f "$p/compressed" ];then
            gzip -1 "$p"/*_depth.npy
            touch "$p/compressed"
        fi
    done
    if ((n>=36)); then break; fi
    sleep 30
done
export HF_HUB_OFFLINE=1
miniconda3/envs/omnivla/bin/python -u train.py > "$d/train.log" 2>&1
