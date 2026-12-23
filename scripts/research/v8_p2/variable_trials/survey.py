from mission import *
from instruction import resolve
scene=json.load(open('data/qa/v8_a_thin_row_barrier_i5wzchtm/thin_rail_scene/metadata.json'))
root=Path(__file__).parent
for rows in [[2,1],[1,2],[1,3],[1],[3,2]]:
 for dest in ['NorthBarn','PackingBarn']:
    try:
        r=Route(scene,ORDERS[0],json.load(open(root/'baseline_colliders.json')),specification=dict(rows=rows,destination=dest,text='test'))
        print(rows,dest,r.visual_clearance_m)
    except Exception as e: print(rows,dest,str(e)[:100])
