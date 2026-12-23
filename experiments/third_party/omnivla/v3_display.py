"""Shared scoring and page layout for V3 replay exports."""
import math


def coverage_of(rows):
    return [len({int(r['y']+6.5) for r in rows if abs(r['x']-x)<1.1 and -6.5<=r['y']<17.5
                     and math.sin(r['yaw'])*(-1)**i>0}) for i,x in enumerate([-9.25,-5.15,0,5.15])]


def dist(a,b):
    return math.hypot(a['x']-b['x'],a['y']-b['y'])


outcomes = {'held':'停稳','lost':'偏离护停','api_failure':'接口中断','contact':'发生接触','review_hold':'核验暂停',
            'lidar_guard':'净空护停','invalid_scan':'测距无效','timeout':'超时','service_error':'推理故障','invalid_action':'动作无效'}
outcomes['resume_mismatch']='断点复核失败'

css="""<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f0;color:#183b34;font:16px/1.65 system-ui}main{width:min(1230px,96%);margin:auto;padding:26px 0 64px}
h1,h2,h3,p{margin:10px 0}h1{font-size:clamp(24px,3.2vw,38px);letter-spacing:-.03em}h2{font-size:23px;margin-top:26px}
a,b{color:#006846}article,aside{padding:16px;border:1px solid #d1ddd2;border-radius:12px;background:white;margin:12px 0}
aside{background:#e4efe6}button,select{color:#163b32;font:inherit;padding:5px 12px;border-radius:7px;background:#fff;border:1px solid #a9c6b8;cursor:pointer}
button.active,button:hover{background:#095c47;color:white}nav{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:10px 0}
input{flex:1;min-width:100px;accent-color:#006846}img,canvas{width:100%;display:block;border-radius:6px}figure{margin:0}
.layout{display:grid;grid-template-columns:1.6fr 1fr;gap:18px}.tiles{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
figcaption,small,p{color:#47645c}figcaption{font-size:14px}canvas{background:#f8faf6}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 monospace}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;white-space:nowrap}td,th{padding:10px;text-align:left;border-bottom:1px solid #dde6de}th{background:#e5eee6}
#decision{min-height:80px}#stage{font-weight:650}summary{cursor:pointer}#clock{font-variant-numeric:tabular-nums}
@media(max-width:780px){.layout{grid-template-columns:1fr}body{font-size:14px}article{padding:10px}main{padding:12px 0}}
</style>"""
def page(title,body):
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title>'+css+'<main>'+body+'</main></html>'
