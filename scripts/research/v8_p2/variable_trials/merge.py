import json
d=json.load(open('row4_BHoHja.json'))
d['cases'].update(json.load(open('variable_GGLUYW.json'))['cases'])
json.dump(d,open('payload.json','w'))
