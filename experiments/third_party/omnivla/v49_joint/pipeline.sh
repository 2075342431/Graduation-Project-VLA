set -eo pipefail
source env.sh
mkdir -p raw features
cp -n ../v48_shared_1222/[AB]??.pt .
python -u cache.py >cache.log 2>&1
python audit.py >audit.log
python -u shared.py >train.log 2>&1
bash evaluate.sh >C.log 2>&1
