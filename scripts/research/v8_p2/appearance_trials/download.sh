set -eo pipefail
ssh act 'docker exec -w /workspace/nav-platform/data/qa/v8_appearance_AmdcUe isaac-sim-601 tar czf - original.json skill.json skill_matrix.json initial.py replay_payload.json arrival.json raw.sh original_matrix.json'|tar xzf -
python3 - <<'PY'
import json
d=json.load(open('original.json'))
d["cases"].update(json.load(open("skill.json"))["cases"])
d['cases'].update(json.load(open('replay_payload.json'))['cases'])
json.dump(d,open('payload.json','w'))
PY
python3 report.py
node check.cjs
