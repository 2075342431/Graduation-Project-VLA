set -eu
(
 source env.sh
 python -u train.py > train.log 2>&1
)
rm -f req res ready done
(source env.sh;exec python -u server.py) >infer.log 2>&1 &
pid=$!
trap 'touch done; wait "$pid" || true' EXIT
until test -f ready; do kill -0 "$pid";sleep 2;done
bash run.sh C >C.log 2>&1
