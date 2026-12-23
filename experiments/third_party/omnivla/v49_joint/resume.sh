set -e
for L in A B;do
 bash run.sh "$L" >>"$L.log" 2>&1
 test $(ls raw/$L*.npz|wc -l) -eq $([ "$L" = A ] && echo 256 || echo 64)
done
