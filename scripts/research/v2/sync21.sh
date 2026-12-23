set -eo pipefail
cd "$(dirname "$0")"
dest="$HOME/桌面/nav-vla/回放/V2.1专家采集"
mkdir -p "$dest"
d=/workspace/nav-platform/data/qa/v21_47kEFx
ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -S /tmp/nav21.sock act "docker exec -i -w $d isaac-sim-601 bash -c 'cat > export21.py; /isaac-sim/python.sh export21.py . preview'" < export21.py
list=$(cd "$dest" && find preview -name '*.jpg' 2>/dev/null|wc -l) || true
ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -S /tmp/nav21.sock act "docker exec -w $d isaac-sim-601 tar cf - stats.json preview" |tar xf - -C "$dest"
python3 publish21.py
