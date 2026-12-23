"""DeepSeek scene checks at progress events; no action or steering tokens."""
from vision import call
from field import mem,root
from pathlib import Path
import base64,json,io
from PIL import Image
events=[(0,'出库绕行'),(68,'进入第1行'),(94,'第1行北端，向第2行转场'),(102,'第2行向南'),(122,'第2行南端，向第3行转场'),(130,'第3行向北'),(151,'第3行北端，向第4行转场'),(159,'第4行向南'),(180,'第4行南端，结束巡检，借第5行北返'),(187,'转场北返，不计巡检'),(208,'北地头去北侧谷仓'),(241,'北侧谷仓停车核验')]
def jpeg(f):
    im=Image.open(f).convert('RGB');im.thumbnail((480,300))
    b=io.BytesIO();im.save(b,'JPEG',quality=84)
    return base64.b64encode(b.getvalue()).decode()
class Review:
    def __init__(self,out):
        self.index=0;self.out=out;self.history=[]
    def check(self,m,frame,t,stopping):
        if self.index>=len(events) or t<1.5:return None
        i,name=events[self.index]
        if m['match']<i and not stopping:return None
        prompt=f"""你负责果园车上层任务核验。出库，依次巡检1至4行，经第五行转场，最后停北侧谷仓。已放行阶段{self.history}。序列定位推测当前为{name}，匹配偏差{m['gap']:.2f}米。图1当前实拍，图2为当前位置的历史匹配图，图3为下一步驾驶目标，转弯时图3视角可能完全不同，不能用图3判断当前位置。请用图1、图2判断是否仍在预期位置。只判断当前画面是否与该阶段及目标相容，是否应放行本阶段。存在绕行空间的障碍不必禁止。不能凭单图声称已巡完某行。返回JSON，decision为continue或hold，reason为简短中文视觉证据。若明显误匹配或不可通行选择hold。"""
        entry=dict(t=t,stage=name,halt=True)
        for n in range(2):
            try:
                records=json.loads((mem/'index.json').read_text())
                matched=mem/records[m['match']]['frame']
                entry.update(matched=matched.name,goal=Path(m['target']).name)
                ans=call(prompt,[jpeg(frame),jpeg(matched),jpeg(m['target'])])
                entry.update(ans)
                entry['halt']=ans['answer']['decision']!='continue'
                break
            except Exception as exc:entry['error']=type(exc).__name__
        if not entry['halt']:
            self.history.append(name);self.index+=1
        with (self.out/'reviews.jsonl').open('a') as f:print(json.dumps(entry,ensure_ascii=False),file=f)
        return entry
