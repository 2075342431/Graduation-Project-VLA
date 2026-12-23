set -eu
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH
exec 8>eval.lock
flock -n 8
rm -f ready req res done
(source env.sh;exec python -u server.py) >infer.log 2>&1 &
pid=$!
trap 'touch done; wait "$pid" || true' EXIT
until test -f ready; do kill -0 "$pid";sleep 2;done
bash run.sh "$1"
