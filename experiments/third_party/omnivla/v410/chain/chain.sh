set -e
until test -f ../opt/F.complete;do sleep 10;done
for L in D E F; do
 bash evaluate.sh "$L" >>"$L.log" 2>&1
 test $(ls "$L"swap?.json|wc -l) -eq 8
done
