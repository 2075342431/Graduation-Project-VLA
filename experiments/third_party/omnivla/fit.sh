set -eo pipefail
d=$(cat more)
py=miniconda3/envs/omnivla/bin/python
"$py" label_more.py
HF_HUB_OFFLINE=1 "$py" -u field_train.py >"$d/train.log" 2>&1
bash start_field.sh candidate
