from publish import *
esc=html.escape
g=json.load(open('grounding.json'));b=json.load(open('bank.json'));a=json.load(open('arrival.json'))
s=cases['retry']['score'];t=s['resolved_task']
def img(data,label):return f'<figure><img width="100%" src="data:image/jpeg;base64,{data}"><figcaption>{label}</figcaption></figure>'
def answer(obj):return esc(str(obj))
h="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V8 · 外观寻址</title><style>body{max-width:1080px;margin:4vw auto;padding:16px;background:#f5f6ef;color:#102e31;font:17px/1.75 system-ui}section{background:white;padding:18px;margin:12px 0;border-radius:14px}figure{margin:5px;flex:1;min-width:195px}figcaption,small{color:#496662;font-size:14px}div{display:flex;flex-wrap:wrap}a{color:#007758}h2{margin-top:36px}</style>
<a href="../../项目报告索引.html">项目索引</a>　/　P2　·　V8 A　·　2026-12-15
<h1>去绿色墙壁蓝顶房子旁边停下来</h1>
<a href="../../回放/P2外观寻址·绿墙蓝顶房子.html">播放车载图像与同步轨迹 →</a>　<a href="证据.json">下载决策证据</a>　<a href="逐例.csv">指标</a>
"""
h+=f"""<section><b>重试 · 车库 → {t['lane']} 号通道 → 北侧谷仓东侧车位</b>　{('停稳通过' if s['status']=='succeeded' else s['status'])}<br>行驶 {s['actual_distance_m']:.2f} 米 · 仿真 {s['active_sim_s']:.1f} 秒 · 距车位 {s['final_distance_m']:.2f} 米 · 航向误差 {s['final_heading_error_deg']:.2f}° · 停稳 {s['stop_hold_s']:.1f} 秒 · 接触 {int(s['obstacle_contact'])} 次</section>
<p>原句直传 VLA 的首轮在 6.77 秒偏出走廊，未接触，未到达。第二轮保持用户指令、起点、权重和安全阈值，低层改用训练提示「从车库出发，巡检一轮，最后到北侧谷仓停稳。」实际只执行导航子目标。第二轮经 2 号通道行驶 56.4 米，距车位 2.06 米时无可核验的前进目标，超时结束。第三轮依据该失败记录在本次选路中临时排除 2 号通道，保留原有训练提示。三轮独立启动，均未使用专家接管。以下展示第三轮数据。</p><h2>01　从历史图像找房子</h2>首轮近景缺少完整屋顶，DeepSeek 返回空结果。用户确认了北侧谷仓。复核只给模型补充「{g['clarification']}」，未提供建筑名。利用先前成功回合的位姿、相机朝向和地图地标重建候选索引，再让模型查看匿名编号的多视角照片。以下名称在本地关联，图中可能有其他建筑。"""
for r in g['results']:
 c=b[r['id']]
 h+=f"<section><b>{c['id']} · {c['name']}</b><div>"
 for i in r['views']:
    v=c['views'][i];h+=img(v['image'],f"{v['case']} · {v['t']} 秒")
 h+='</div>'+answer(r['answer']['details'])+'</section>'
h+=f"""<h2>02　目标消歧和独立复核</h2><section>{answer(g['search']['answer']['reason'])}<p>{answer(g['verify']['answer']['reason'])}</p>建筑中心 {t['center'][:2]} m。取历史成功停车目标 {t['park'][:2]} m，车头向西。</section>
<h2>03　全程净空与路线选择</h2><section>"""
for k,c in t['candidates'].items():
 h+=f"<p>{k} 号通道　"+(answer(c['rejected']).replace('incompatible north approach','北端转向及末段对正空间不足') if 'rejected' in c else f"路线 {c['length_m']} m，净空 {c['clearance_m']} m")+'</p>'
h+=answer(t['choice']['answer']['reason'])+'</section><h2>04　执行与反馈</h2><section>'
for e in s['slow_decisions']:
 if e['kind']!='request':h+=f"<p>{e['t']:.1f} 秒　"+('采纳' if e.get('applied') else '未采纳')+'　'+answer(e.get('advice',{}).get('reason',e.get('error',e['kind'])))+'</p>'
h+='</section><h2>05　末段影像复核</h2><section><div>'
for j in [-12,-6,-1]:
 time,data=cases['retry']['frames'][j];h+=img(data,f'{time} 秒')
h+='</div>'+answer(a['answer'])+'</section><p>末段图像为跑后复核。位姿使用仿真里程计，停车由本地距离、航向、停稳和接触检查判定。视觉检索限于本轮历史索引，有历史车位且满足北端接近几何的目标才能执行。未验证未知建筑探索或仅靠原句唯一定位。</p>'
(out/'index.html').write_text(h)
(out/'证据.json').write_text(json.dumps(dict(grounding=g,attempts={k:c['score']['resolved_task'] for k,c in cases.items()},route=t,arrival=a,events=events,checkpoint=s['checkpoint']),ensure_ascii=False,indent=2))
pairs=json.load(open('pairs.json'));review=json.load(open('review.json'))
h+='<h2>06　按位姿重新检索 · 跑后对照</h2>'
for p in pairs:
 h+='<div>'+img(p['image'],f"当前 {p['t']} 秒")+img(p['ref'],f"历史 {p['case']} · {p['u']} 秒 · 位置差 {p['gap']:.2f} m")+'</div>'
h+='<section>'+answer(review['answer'])+'</section>'
(out/'index.html').write_text(h)
f=out/'证据.json'
f.write_text(json.dumps(dict(**json.loads(f.read_text()),matched=review,pairs=[{k:v for k,v in p.items() if k not in ('image','ref')} for p in pairs]),ensure_ascii=False,indent=2))
idx=root/'项目报告索引.html'
import re
v=idx.read_text()
m=re.search('<main[^>]*>',v) or re.search('<body[^>]*>',v)
if 'P2外观寻址/index.html' not in v:idx.write_text(v[:m.end()]+'<p style="padding:18px;background:#def1e8"><a href="架构报告/P2外观寻址/index.html">P2 · 绿墙蓝顶房子 · 目标检索、三轮驾驶与停车核验</a></p>'+v[m.end():])
