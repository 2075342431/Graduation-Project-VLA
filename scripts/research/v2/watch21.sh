#!/bin/bash
set -u
cd "$(dirname "$0")"
dest="$HOME/桌面/nav-vla/回放/V2.1专家采集"
d=/workspace/nav-platform/data/qa/v21_47kEFx
remote=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -S /tmp/nav21.sock act)
for i in {1..180}; do
    date
    state=$("${remote[@]}" "docker exec -w $d isaac-sim-601 bash -c 'cat */results.jsonl|wc -l;grep -l Traceback *.log || true'") || { sleep 60; continue; }
    echo "$state"
    n=$(head -1 <<<"$state")
    have=$(python3 -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$dest/stats.json")
    if (( n>=have+20 || n==200 )) || [[ "$state" == *.log ]]; then
        if timeout 900 bash sync21.sh; then
            if (( n==200 )) || [[ "$state" == *.log ]]; then exit; fi
        fi
    fi
    sleep 120
done
