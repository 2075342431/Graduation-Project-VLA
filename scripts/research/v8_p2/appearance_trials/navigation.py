from mission import *
from vision import call,root
def resolve(text):
    spec=json.load(open(root/'target.json'))
    if spec['text']!=text: raise ValueError('unexpected instruction')
    grounding=json.load(open(root/'grounding.json'))
    assert grounding['verify']['answer']['match'] is True
    scene=json.load(open('data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene/metadata.json'))
    candidates={}
    for lane in range(1,len(scene['navigation']['tasks'])+1):
        try:
            r=Route(scene,ORDERS[0],json.load(open(root/'baseline_colliders.json')),transit=lane,specification=spec)
            candidates[lane]=dict(length_m=round(r.arc[-1],2),clearance_m=round(min(r.min_clearance,r.visual_clearance_m),2))
        except ValueError as e:candidates[lane]=dict(rejected=str(e))
    print(candidates,flush=True)
    previous=json.load(open(root/"skill/metrics.json"))
    if previous["status"]=="stalled" and previous["destination_prim"]==spec["prim"]:
        candidates[previous["resolved_task"]["lane"]]["rejected"]="本任务刚在该路线末段无进展，换路重试，未判为物理封堵"
    choice=call(f'从车库去已核验的建筑旁停车，无巡检任务。停车位{spec["park"]}。可用果行通道及全程测量{candidates}。严禁选rejected，净空满足时优先选择短路线。返回JSON lane整数和reason中文理由。',[])
    lane=choice['answer']['lane']
    if type(lane)!=int or 'length_m' not in candidates[lane]:raise ValueError('unsafe')
    return dict(spec,lane=lane,candidates=candidates,choice=choice)
if __name__=='__main__':print(resolve(json.load(open(root/'target.json'))['text'])['choice'])
