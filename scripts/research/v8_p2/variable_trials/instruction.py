import json, os
from urllib.request import Request,urlopen

def resolve(text):
    prompt="""把农业巡检指令解析为JSON。rows按明确指定的行序列出整数，范围1到5。destination为NorthBarn（北侧谷仓）或PackingBarn（东南分拣仓）。出发地车库。行序或终点含糊、不支持、仅靠外观无法识别则返回空对象。"""
    req=Request("https://api.deepseek.com/chat/completions",data=json.dumps(dict(model="deepseek-flash",messages=[dict(role="system",content=prompt),dict(role="user",content=text)],response_format=dict(type="json_object"),temperature=0,thinking=dict(type="disabled"),max_tokens=100)).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+os.environ["DEEPSEEK_API_KEY"]})
    with urlopen(req,timeout=15) as f:
        reply=json.load(f)
    raw=json.loads(reply["choices"][0]["message"]["content"])
    rows=raw.get("rows")
    if not isinstance(rows,list) or not rows or any(type(i)!=int or not 1<=i<=5 for i in rows) or len(set(rows))!=len(rows) or raw.get("destination") not in ("NorthBarn","PackingBarn"):
        raise ValueError("ambiguous or unsupported mission")
    return dict(rows=rows,destination=raw["destination"],text=text,request_id=reply.get("id"))
