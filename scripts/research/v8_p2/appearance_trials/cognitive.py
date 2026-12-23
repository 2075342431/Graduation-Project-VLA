"""Event-driven high-level policy. No motion commands and no cloud stop authority."""
import json, os, time, math
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
from scripts.research.v8_slow.slow import Candidate,ObservationPacket,ValidatedSlowSystem,build_prompt

class Provider:
    def decide(self,packet):
        prompt=build_prompt(packet)+"""请先从指令提取 rows 实际作业行列表，无巡检时为空，通行不算作业、destination 用 NorthBarn 等英文标识。JSON 增加 rows 和 destination。选择能继续执行任务的未封闭路线。沿已核验路线，不自行编坐标。输出 action=select_route、route_id、该候选的skill、target=null、confidence、reason、evidence。未完成巡检前禁止停靠。"""
        payload=dict(model='deepseek-flash',messages=[dict(role='user',content=prompt)],temperature=0,thinking={'type':'disabled'},response_format={'type':'json_object'},max_tokens=360)
        req=Request('https://api.deepseek.com/chat/completions',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY'],'Content-Type':'application/json'})
        with urlopen(req,timeout=8) as f:
            answer=json.load(f)
        result=json.loads(answer['choices'][0]['message']['content'])
        if result.get('rows')!=packet.task['instruction']['rows'] or result.get('destination')!=packet.task['instruction']['destination']:raise ValueError('task disagreement')
        result['request_id']=answer.get('id')
        return result

class Planner:
    def __init__(self,out):
        self.file=out/'decisions.jsonl'
        self.pool=ThreadPoolExecutor(1)
        self.agent=ValidatedSlowSystem(Provider())
        self.pending=None
        self.blocked=()
        self.count=0

    def log(self,**kw):
        with self.file.open('a') as f:f.write(json.dumps(kw,ensure_ascii=False,default=str)+'\n')

    def request(self,trigger,task,pose,progress,routes,hits,stamp):
        self.count+=1
        candidates=[]
        for rid,r in routes.items():
            sections=r.segments
            j=min(progress['next'],len(sections)-1)
            edge=sections[j]
            skill=('dock' if edge.name.startswith('dock_') else 'row_follow' if edge.row else 'headland_turn' if 'turn' in edge.name or 'headland' in edge.name else 'transit')
            candidates.append(Candidate(rid,(rid,),round(float(r.arc[-1]-r.arc[edge.start]),2),float(r.visual_clearance_m),skill=skill,xy=tuple(map(tuple,r.points[edge.start:edge.end+1]))))
        p=ObservationPacket(trigger,{'instruction':task,'landmarks':[task['destination']],'covered_required_before_dock':True},tuple(pose),progress,tuple(candidates),memory_hits=tuple(hits),blocked_edges=self.blocked)
        self.log(kind='request',sequence=self.count,t=stamp,packet=json.loads(build_prompt(p).split('\n')[-1]))
        self.pending=(self.count,p,self.pool.submit(self.agent.decide,p),time.monotonic())

    def accept(self,stamp,covered,apply=True):
        if not self.pending:return None
        n,p,f,wall=self.pending
        if not f.done() and not apply:return None
        self.pending=None
        try:
            d=f.result(timeout=0)
            c=next(c for c in p.candidates if c.route_id==d.route_id)
            if c.route_id in self.blocked or c.clearance_m<.60 or d.skill!=c.skill or d.action!='select_route' or d.target is not None or (c.skill=='dock' and not covered):
                raise ValueError('local veto')
            self.log(kind='decision',sequence=n,t=stamp,wall_s=time.monotonic()-wall,applied=apply,advice=d.as_dict(),request_id=d.raw.get('request_id'))
            return c.route_id if apply else None
        except Exception as exc:
            self.log(kind='fallback',sequence=n,t=stamp,error=type(exc).__name__,applied=False)
            return None
