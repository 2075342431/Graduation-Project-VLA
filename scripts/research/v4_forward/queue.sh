set -eu
umask 022
while ! test -f val.log.exit; do sleep 4; done
test "$(cat val.log.exit)" = 0
bash run.sh goal_lora
