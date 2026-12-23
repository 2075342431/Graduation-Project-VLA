set -e
d=$(cat more)
until test -s "$d/coach/run.log" && [ "$(grep -c '^RESULT' "$d/coach/run.log")" -ge 4 ];do sleep 10;done
sleep 12
bash fit.sh
