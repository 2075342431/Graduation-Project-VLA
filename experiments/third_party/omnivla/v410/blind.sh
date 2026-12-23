set -e
for L in D E F;do
 if test -f "$L.complete";then continue;fi
 bash evaluate.sh "$L" >>"$L.log" 2>&1
 test $(ls "$L"??3.json|wc -l) -eq 52 && test $(ls "$L"s??.npz|wc -l) -eq 8 || exit 2
 touch "$L.complete"
done
