import base64,json,io
from pathlib import Path
from PIL import Image
from vision import call
qa=Path('/workspace/nav-platform/data/qa')
bank=json.load(open(qa/'v8_appearance_AmdcUe/bank.json'))
records=json.load(open(qa/'v21_47kEFx/stats.json'))
names=['从车库出来，避让拖拉机，接近第1行入口','从南端进入并向北巡完第1行','换入第2行向南巡完','换入第3行向北巡完','换入第4行向南巡完','到北侧谷仓停靠']
def encode(data):
    im=Image.open(io.BytesIO(data)).convert('RGB');im.thumbnail((480,320));f=io.BytesIO();im.save(f,'JPEG',quality=84)
    return base64.b64encode(f.getvalue()).decode()
def candidates(phase):
    result={}
    if phase in (0,5):
        for row in bank:
            if row['name']=='北侧谷仓' and phase==5 or phase==0:
                for v in row['views']:
                    if phase==0 and not (v['case'] in ['A_pack','B_fork'] and v['t']<25):continue
                    result[v['case']+'_'+str(v['t'])]=base64.b64decode(v['image'])
                    if len(result)==3:break
            if len(result)>=3:break
    if phase<5:
        i=max(phase,1)
        for r in records:
            if r['layout']=='A' and r['mode']=='entry' and r['lane']==i and r['spawn'][2]*(-1)**(i+1)>0:
                k=30 if phase==0 else r['frames']*30
                result[r['id']+'_'+str(k)]=(qa/'v21_47kEFx/A'/r['id']/f'{k}_front.jpg').read_bytes()
    return list(result.items())
def decide(phase,history,frame,previous):
    pool=candidates(phase)
    prompt=f"""你是车载视觉任务决策层。按序执行{names}。当前阶段{names[phase]}。先给你{len(pool)}张记忆检索候选，编号从0起，随后是{len(history)}张较早实拍，最后一张才是当前实拍。核验候选，选择能引导当前阶段的目标视图。历史指令仅供参考{previous}。车库在车后，拖拉机是障碍物，不能靠它判断还在车库！主动观察左右可通行区域，前方有障碍时若侧方有空间明确下达向哪侧绕行的英文短指令，不能径直撞向障碍；无安全方向则stop。1号行是最左侧两边都有树的完整果行。每巡完整行才advance，北侧谷仓绿墙白窗蓝灰顶黄黑杆，最后到达才stop。返回JSON，target为候选整数编号，verified布尔表示是否有可用参考，reason为核验及决策依据中文，action为continue或advance或stop，instruction为给驾驶模型的一句具体英文指令，不用坐标。"""
    images=[]
    from PIL import ImageDraw
    for idx,(_,b) in enumerate(pool):
        im=Image.open(io.BytesIO(b)).convert('RGB')
        im.thumbnail((400,300))
        d=ImageDraw.Draw(im);d.rectangle((0,0,92,23),fill='white');d.text((4,4),f'MEMORY {idx}',fill='black')
        buf=io.BytesIO();im.save(buf,format='JPEG');images.append(encode(buf.getvalue()))
    rejected=[]
    for attempt in range(2):
        event=call(prompt+f" 只允许target取{list(range(len(pool)))}。按图左上角MEMORY编号选择，未标号的实拍不能选。",images+history+[encode(frame)])
        k=event['answer'].get('target')
        if type(k)==int and 0<=k<len(pool):break
        rejected.append(dict(request_id=event['request_id'],invalid=k))
    event['rejected']=rejected
    a=event['answer'];k=a['target']
    if a['verified'] is not True or type(k)!=int or not 0<=k<len(pool):a['verified']=False;a['action']='stop';k=0
    event.update(candidates=[n for n,_ in pool],selected=pool[k][0] if a['verified'] else None,phase=phase)
    return event,pool[k][1]
