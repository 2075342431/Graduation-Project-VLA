set -eu
cd "$(dirname "$0")"
exec 8>eval.lock
flock -n 8
rm -f ready req res done
(source env.sh; exec python -u serve.py) >server.log 2>&1 &
pid=$!
trap 'touch done; wait "$pid" || true' EXIT
until test -f ready;do kill -0 "$pid";sleep 2;done
bash run.sh
