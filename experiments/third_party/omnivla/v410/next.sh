set -e
until test -f ../final/F.complete;do sleep 10;done
bash run.sh G >>G.log 2>&1
test $(ls raw/*.npz|wc -l) -eq 48
cp ../../v49_joint_1222/[AB]??.pt .
(source env.sh;python -u adapt.py) >train.log 2>&1
bash blind.sh
