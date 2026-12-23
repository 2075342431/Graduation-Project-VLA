from pathlib import Path
import re,html,json
root=Path.home()/'桌面/nav-vla'
p=root/'v4/V4.6语言驾驶专项'
data=json.loads((p/'instructions.json').read_text())
trace=(p/'infer.log').read_text().split('best 1500')[-1].strip().splitlines()
rows=''
for line in (p/'C.log').read_text().splitlines():
 if not line.startswith('END '):continue
 _,uid,status,d,yaw,f=line.split()
 i,k=map(int,uid[1:])
 t=trace[4*i+k]
 assert data['test'][i][k] in t and float(f)==0
 rows+=f'<tr><td>{uid}</td><td>{html.escape(data["test"][i][k])}</td><td>{["左转","右转","直行","停车"][int(t[-1])]}</td><td>{d}</td><td>{float(yaw)*57.29578:.1f}°</td><td>{"通过" if status=="success" else "失败"}</td></tr>'
assert rows.count('<tr>')==16 and rows.count('通过')==13
(p/'index.html').write_text(f"""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V4.6 语言驾驶专项</title><style>body{{max-width:940px;margin:4% auto;padding:16px;color:#123c33;background:#f6f8f4;font:17px/1.7 system-ui}}table{{background:white;border-collapse:collapse;width:100%}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}article{{overflow:auto}}b{{color:#a03422}}a{{color:#126556}}</style><a href="../index.html">← V4 报告</a>
<h1>四类局部动作 · 13/16 完成</h1><p>Isaac Sim　2026-12-22　首动作正确 14/16　接触 0/16</p>
<b>安全结论　禁止依赖语言模型紧急制动。C33 收到英文刹车请求后右转约 88°，净位移 1.40 米。上层必须有独立停车通道。</b>
<p>左转 3/4，右转 4/4，直行 3/4，停车 3/4。C20 把“往左拐一个直角然后停车”先判为停车，又重新起步，只转了约 46°。C02 正确选择直行，提前停在 1.19 米。建议优先处理复合指令、停车锁定和进度估计，并在新句式上重测。</p>
<article><table><tr><th>回合</th><th>未见指令</th><th>首动作</th><th>净位移 m</th><th>转角</th><th>结果</th></tr>{rows}</table></article>
<h2>如何读这组结果</h2><p>行外空地低速起步。A 8 个指定起点各 4 个专家回合，352 个时刻。B 2 个起点 8 回合，88 个时刻。C 4 个起点各 4 次闭环。复位后有物理偏差。120 条训练表达、4 条验证、16 条测试。每个测试句仅跑一次。V4.5 的通道驾驶与此处短动作任务不同，成功率不能直接比较。</p>
<p>冻结 OmniVLA 编码器，新训练意图分类与六档动作策略。前左右图、两帧前视历史、速度、角速度、相对航向与净位移。无目标图、外部目标距离和记忆检索。固定 90°、1.5 米，未验证任意数值或视觉选路。B 选第 1500/1600 步。转向角误差小于 0.22 rad，净位移 0.6 至 2.6 米，直行和停车位移误差小于 0.22 米且偏航小于 0.15 rad，均需停稳超过 1 秒。</p>
<p>远端 act 容器 /workspace/nav-platform/data/qa/v46_lang_1222，best.pt 为独立专项模型。此版未接入正式运行时。</p>
<a href="instructions.json">指令清单</a> · <a href="train.log">训练日志</a> · <a href="infer.log">意图和首动作</a> · <a href="C.log">闭环记录</a> · <a href="code.zip">复现代码</a></html>""")
links=''
for q in sorted((root/'v4').glob('V4*'),reverse=True):
 f=q/'index.html' if q.is_dir() else q
 assert f.exists()
 links+=f'<p><a href="{f.relative_to(root/"v4")}">{q.name}</a></p>'
(root/'v4/index.html').write_text('<!doctype html><meta charset=utf-8><title>V4 报告</title><style>body{margin:5% auto;max-width:820px;font:18px/1.6 system-ui}a{color:#126556}</style><h1>V4 驾驶训练与评估</h1>'+links)
idx=root/'项目报告索引.html'
s=idx.read_text()
if 'V4.6语言驾驶专项' not in s:
 i=s.index('<section class="primary">')
 idx.write_text(s[:i]+'<section class="primary"><h2><a href="v4/V4.6语言驾驶专项/index.html">V4.6 语言驾驶专项</a></h2>13/16 完成，英文制动请求存在误转风险。 <a href="v4/index.html">V4 全部报告</a></section>'+s[i:])
