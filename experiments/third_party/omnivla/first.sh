set -e
d=$(cat more)
until [ "$(wc -l < "$d/A/results.jsonl")" -eq 20 ];do sleep 8;done
bash start_field.sh base coach
