set -e
cd /workspace/nav-platform
d=$1
for x in A B;do
 ROS_DOMAIN_ID=218 bash scripts/research/v2/collect21.sh "$x" "$d" >"$d/$x.log" 2>&1
 test "$(wc -l <"$d/$x/results.jsonl")" = 100
done
touch "$d/complete"
