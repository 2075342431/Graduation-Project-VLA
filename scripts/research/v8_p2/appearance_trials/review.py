from vision import *
pairs=json.load(open(root/'pairs.json'))
if not pairs:raise ValueError()
r=call('按当前图、历史图交替给出配对，按位姿检索。检查每对可见结构与环境是否支持同一地点，说明不能判定的细节，不推断停车状态。JSON verdict和reason中文。',[im for p in pairs for im in (p['image'],p['ref'])])
(root/'review.json').write_text(json.dumps(r,ensure_ascii=False))
print(r)
