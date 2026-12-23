from pathlib import Path
src=Path('field_report.py').read_text().replace("titles={'base'", "titles={'renewcloud':'换行 LoRA · DeepSeek','origin':'新定位 · 原版','renew':'新定位 · 换行 LoRA','base'").replace("v not in ('cloud'", "v not in ('renewcloud','renew','origin','cloud'").replace("if(D['verified/mission']){md.value='verified'", "if(D['renewcloud/mission']){md.value='renewcloud'")
exec(src[:src.index('top="""')])
rows=[]
for key in ['verified','origin','renew','renewcloud']:
    a=runs[key+'/mission']
    q=stats[key+'/mission']
    rows.append([titles[key],reason[q['status']],a[-1]['t'],str(coverage_for(a)),q['contact'],round(q['goal_error'],3),str(q['takeovers'])+'/'+str(q['teacher']),f"{100*q['takeovers']/q['teacher']:.2f}%",sum(r['match'].get('corrected',False) for r in a)])
metrics=read(p/'turnfit/metrics.jsonl')
b=min(metrics[1:],key=lambda x:x['ade'])
def rate(name):
    s=stats[name+'/mission']
    return s['takeovers']/s['teacher']
top=f"""<h2>本轮 · 视觉重定位与跨行接管训练</h2><aside>相同定位下，换行 LoRA 相对原版接管率变化 {(rate('renew')-rate('origin'))*100:+.2f} 个百分点。接管帧数除以有专家判断的决策帧数。提前中止时应同时看覆盖和停车结果。每组仅一次，同场同路线，含专家辅助。</aside>"""
top+=table('权重 结束 秒 四行覆盖/24 接触 停车目标距离/m 接管帧/决策 接管率 重定位',rows)
top+='<p>首行为历史真值定位及云端核验，后三行使用已知起点、仿真速度积分和仿真航向，中间两组关闭云端核验，末组启用 DeepSeek Flash 三图核验并关闭深度思考。专家按真实车位与图像目标对应位置计算转向，匹配距离超过 0.32 m 或方向误差超过 0.32 rad 时接管。均未使用拓扑图。覆盖按同方向经过的 1 m 分段统计。</p>'
for title,lo,hi in [('北端 1→2',94,102),('南端 2→3',122,130),('北端 3→4',151,159)]:
    for k in ['origin','renew','renewcloud']:
        a=[r for r in runs[k+'/mission'] if r['teacher'] and lo<=r['match']['match']<hi]
        if k=='origin':top+='<b>'+title+'</b> '
        top+=titles[k]+' '+str(sum(r['takeover'] for r in a))+'/'+str(len(a))+'　'
    top+='<br>'
detail=f"""<h2>跨行监督 · 第 {b['epoch']} 轮入选</h2>
<main><article>训练损失（绿）与验证损失（橙）{graph(['train','val'])}</article><article>验证 ADE（米）{graph(['ade'])}</article></main>"""
detail+=table('轮次 训练损失 验证损失 ADE/m',[[m['epoch'],round(m['train'],5) if m['train'] else '—',round(m['val'],5),round(m['ade'],5)] for m in metrics])
detail+='<article>从原版开始训练 rank 8 LoRA。上一轮连续五帧接管且无接触的窗口插值成 8 个未来车体路点。按时间窗取北端、南端、转场和谷仓接近共 187 个重叠样本，另留 58 个北端 3→4 附近样本验证。样本来自同一回合，不能作为独立泛化成绩。</article><h2>重定位逻辑</h2><article>正常使用三帧图像与位姿滑窗检索。reloc.py 使用 features.py 的 ResNet18 全库比对，旧锚点距离超过 1.8 m、候选相差超过四帧时，检查新候选距离、方向和视觉距离后重置索引。保留连续里程计位置。349 帧历史复算，原积分平均误差 0.510 m，加入仿真航向后约 0.064 m，直接视觉拉回反升至 0.156 m，已取消。audit_reloc.py 人为向前错开 12 帧，7 次中 6 次立即回到旧日志索引 ±2 帧，另一次 5 步。此测试有位置先验。turn_train.py 训练，renew_server.py 加载两组模型，make_renew.py 连接仿真。</article>'
ev=[r['event'] for r in runs['renewcloud/mission'] if r['event']]
top+=f'<aside>DeepSeek 三图核验 · 阶段事件 {len(ev)}，收到响应 {sum(bool(e.get("request_id")) for e in ev)}，放行 {sum(not e["halt"] for e in ev)}。仅判断是否继续，不输出方向。<br>离线误差降低，整程接管率升高，暂保留原版。下一步应分离直行和转弯采样，加入直行回放，按多起点闭环接管率筛选。</aside>'
viewer=viewer.replace('</header>','</header>'+top,1).replace(overview,detail+'<h2>历次实验</h2>'+overview,1)
viewer=viewer.replace("['匹配 #'", "['全库候选 '+(m.anchor??'—')+(m.corrected?' · 已重定位':''),'匹配 #'")
intro=intro.replace('</header>','</header>'+top+detail+'<h2>历史实验与基础接口</h2>',1)
for path,content in [(page,intro),(p/'index.html',viewer)]:
    path.write_text('<!doctype html><meta charset=utf-8><title>'+('最新流程与代码架构' if path==page else folder)+'</title>'+style+content)
print(rows)
