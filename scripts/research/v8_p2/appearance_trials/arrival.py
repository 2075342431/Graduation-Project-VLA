from vision import *
d=json.load(open(root/'replay_payload.json'))['cases']['retry']
g=json.load(open(root/'grounding.json'))
b=json.load(open(root/'bank.json'))[g['search']['answer']['id']]
frames=[d['frames'][j] for j in (-12,-6,-1)]
r=call('前三张是本次行驶最后阶段的画面，后两张为历史参考。请核对是否同一建筑，说明可见特征和不能确认的细节，不能用图片认定车辆停稳。JSON字段 verdict、reason，中文。',[f[1] for f in frames]+[b['views'][i]['image'] for i in [0,-3]])
r['times']=[f[0] for f in frames]
(root/'arrival.json').write_text(json.dumps(r,ensure_ascii=False))
print(r)
