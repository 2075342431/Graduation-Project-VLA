import os,json,sys
from urllib.request import Request,urlopen
from pathlib import Path
root=Path(__file__).parent
def call(prompt,imgs):
 content=[dict(type='text',text=prompt)]+[dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+im)) for im in imgs]
 req=Request('https://api.deepseek.com/chat/completions',data=json.dumps(dict(model='deepseek-flash',messages=[dict(role='user',content=content)],temperature=0,thinking={'type':'disabled'},response_format={'type':'json_object'},max_tokens=550)).encode(),headers={'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY'],'Content-Type':'application/json'})
 with urlopen(req,timeout=40) as f:r=json.load(f)
 return dict(request_id=r['id'],answer=json.loads(r['choices'][0]['message']['content']))
if __name__=='__main__':
 bank=json.load(open(root/'bank.json'))
 text=sys.argv[1]
 log=dict(text=text,results=[])
 for b in bank:
    if not b['views']:continue
    indexes=sorted(set([0,len(b['views'])//2,max(0,len(b['views'])-3),len(b['views'])-1]))
    views=[b['views'][i] for i in indexes]
    result=call(f'检索目标「{text}」。这些图按地图位置召回，可能遮挡或混入别的物体。判断是否有符合描述的建筑，区分红色三角山墙和屋顶。输出JSON possible布尔值，details中文描述墙、屋面、窗户、周边参照物与不确定性。',[v['image'] for v in views])
    log['results'].append(dict(id=b['id'],views=indexes,**result))
    (root/'grounding.json').write_text(json.dumps(log,ensure_ascii=False))
    print(result,flush=True)
 extra=sys.argv[2] if len(sys.argv)>2 else ''
 log['clarification']=extra
 result=call(f'任务{text}。用户补充外观线索为{extra}。以下是记忆检索结果{log["results"]}。选择符合线索的唯一建筑，证据不足返回null。输出JSON id整数或null，reason中文说明。',[])
 log['search']=result
 print(result,flush=True)
 i=result['answer']['id']
 if type(i)!=int or not 0<=i<len(bank):raise ValueError('ambiguous')
 b=bank[i]
 if len(b['views'])<2:raise ValueError('insufficient evidence')
 verify=call(f'指令{text}，补充{extra}。请独立核验照片中是否可见对应建筑，区分屋顶与三角山墙。输出JSON match布尔值，reason中文说明。',[v['image'] for v in b['views'][::2]]+[b['views'][-3]['image']])
 log['verify']=verify
 print(verify)
 (root/'grounding.json').write_text(json.dumps(log,ensure_ascii=False))
 if verify['answer']['match'] is not True or not b['park']:raise ValueError('unverified')
 (root/'target.json').write_text(json.dumps(dict(text=text,destination=b['prim'].split('/')[-1],prim=b['prim'],park=b['park'],center=b['center'],rows=[]),ensure_ascii=False))
