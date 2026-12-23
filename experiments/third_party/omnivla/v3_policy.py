"""V8 driving policies. Only the assisted branch can request an expert."""
import base64
import io
import json
import math
import os
import time
import urllib.request

import numpy as np
from PIL import Image

MODES = ('assisted', 'pure_vlm', 'collaborative')
TASK = '车库出发绕过拖拉机，依次巡检1、2、3、4行，借第5行北返，停靠北侧谷仓。严禁穿过种植带。'
SKILLS = ('left','right','forward','slow','stop','recover_left','recover_right','bypass_left','bypass_right')
ASTRA = 'gpt-6.3-astra'


def scan_summary(scan):
    if scan is None:
        return None
    ray = np.asarray(scan).reshape(-1)
    angle = np.linspace(-180, 180, len(ray), endpoint=False)
    valid = np.isfinite(ray) & (ray > 0)
    sectors = {}
    for name, center in [('前',0),('左前',45),('左',90),('后',180),('右',-90),('右前',-45)]:
        hits = ray[valid & (np.abs((angle-center+180)%360-180) <= 22.5)]
        sectors[name] = round(float(hits.min()),2) if hits.size else None
    if sectors['前'] is None:
        return None
    sectors['最近'] = float(ray[valid].min())
    return sectors


def encode(path):
    with Image.open(path) as im:
        im.thumbnail((448,288))
        buf = io.BytesIO()
        im.convert('RGB').save(buf, 'JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def validate(mode, answer, candidates):
    if not isinstance(answer,dict) or not isinstance(answer.get('reason'),str):
        raise ValueError('reason')
    if mode == 'assisted':
        if answer.get('decision') not in ('continue','hold'):
            raise ValueError('decision')
        return
    if answer.get('intent') not in SKILLS:
        raise ValueError('intent')
    if mode == 'collaborative':
        if type(answer.get('goal')) is not int or answer['goal'] not in candidates:
            raise ValueError('goal')
        return
    actions = answer.get('actions')
    if not isinstance(actions,list) or not 1 <= len(actions) <= 6:
        raise ValueError('actions')
    duration = 0
    for act in actions:
        if not isinstance(act,dict) or any(type(act.get(k)) not in (int,float) or not math.isfinite(act[k])
                                          for k in ('v','w','duration')):
            raise ValueError('format')
        v, w, dt = act['v'], act['w'], act['duration']
        if not 0 <= v <= .3 or abs(w) > .3 or (v == 0 and w != 0):
            raise ValueError('speed')
        if dt not in (.5,1,1.5,2,2.5,3) or (answer['intent']=='stop' and v != 0):
            raise ValueError('duration or stop')
        duration += dt
    if duration > 3:
        raise ValueError('horizon')


def ask(mode, prompt, images, candidates):
    direct = mode == 'pure_vlm'
    key = os.environ['ASTRA_API_KEY' if direct else 'DEEPSEEK_API_KEY']
    base = os.environ.get('ASTRA_URL','http://localhost:8080/v1') if direct else 'https://api.deepseek.com'
    model = ASTRA if direct else 'deepseek-flash'
    opts = dict(reasoning_effort='medium') if direct else dict(thinking={'type':'disabled'},temperature=0,max_tokens=550)
    content = [dict(type='text',text=prompt)]
    content.extend(dict(type='image_url',image_url=dict(url=encode(path))) for path in images)
    body = dict(model=model, messages=[dict(role='user',content=content)],
                response_format={'type':'json_object'}, **opts)
    req = urllib.request.Request(base+'/chat/completions',data=json.dumps(body).encode(),
                                 headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if direct else urllib.request.build_opener()
    event = dict(model=model, options=opts, attempts=[], halt=True)
    for attempt_index in range(2):
        start = time.monotonic()
        attempt = {}
        try:
            with opener.open(req,timeout=55) as response:
                result = json.load(response)
            attempt.update(id=result.get('id'), usage=result.get('usage'),model=result.get('model'))
            if direct and result.get('model') != model:
                raise ValueError('model')
            answer = json.loads(result['choices'][0]['message']['content'])
            validate(mode,answer,candidates)
            event.update(answer=answer,halt=answer.get('decision')=='hold')
            break
        except Exception as exc:
            attempt.update(error=type(exc).__name__,code=getattr(exc,'code',None))
            if direct and attempt_index == 0 and (
                    attempt['code'] in (429, 500, 502, 503, 504)
                    or (attempt['code'] is None and isinstance(exc,OSError))):
                attempt['retry_wait'] = 15
        finally:
            attempt['seconds'] = round(time.monotonic()-start,3)
            event['attempts'].append(attempt)
        if 'retry_wait' in attempt:
            time.sleep(attempt['retry_wait'])
    return event


def decide(mode, stage, views, matched, candidates, state):
    prompt = TASK + ' 当前估计阶段为'+stage+'。前四图按前、左、右、后顺序提供。'
    prompt += '第五图是当前位置历史匹配。后续为可选目标图，依次编号'+str(list(candidates))
    prompt += '。核对实时画面与记忆，勿把目标视角当当前位置。反馈'+json.dumps(state,ensure_ascii=False)
    if mode == 'assisted':
        prompt += '。阶段相容且可通行就放行，明显错位或阻塞暂停。返回JSON，decision为continue或hold，reason为一句中文证据。'
    else:
        prompt += '。返回JSON，reason是一句中文视觉依据，intent限定'+str(SKILLS)+'。'
        if mode == 'pure_vlm':
            prompt += ('你直接控制车辆。利用目标图预测走向，尽量保持行中，提前修正，控制转角。'
                       'actions为按序执行的非空数组，每项v为前进速度0到0.3米每秒，w为角速度-0.3到0.3弧度每秒，左正右负，'
                       'duration为0.5秒的正整数倍，总时长最多3秒，停车v和w都为0，禁止原地旋转。')
        else:
            prompt += '根据偏差主动选择驾驶意图和一个可达目标。goal必须是上述目标图编号之一的整数。'
    return ask(mode,prompt,[*views,matched,*candidates.values()],candidates)


class Driver:
    def __init__(self, mode, bank, events, end, predict):
        self.mode, self.bank, self.events, self.end = mode, bank, events, end
        self.predict = predict
        self.next_call = 0
        self.stage = -1
        self.history = []
        self.actions = []
        self.goal = None
        self.intent = None

    def step(self, t, views, match, scan, measured):
        i = match['match']
        phase = max(k for k,(j,_) in enumerate(self.events) if i>=j)
        stage = self.events[phase][1]
        default = match['goal']
        direct = self.mode == 'pure_vlm'
        coop = self.mode == 'collaborative'
        event = None
        if direct:
            refresh = not self.actions or match['corrected'] or phase != self.stage
        elif coop:
            refresh = (phase != self.stage or t>=self.next_call or match['corrected']
                       or self.goal is None or self.goal<=i or match['gap']>1.0)
        else:
            refresh = phase > self.stage
        if refresh:
            choices = [default]
            if coop:
                choices = sorted(set([min(i+1,self.end),default,min(default+2,self.end)]))
            state = dict(净空米=scan,当前速度与角速度=measured,匹配偏差米=round(match['gap'],2),
                         近期动作=self.history[-3:],重定位=match['corrected'])
            event = decide(self.mode,stage,views,self.bank[i],{j:self.bank[j] for j in choices},state)
            event.update(stage=stage,t=t,candidates=choices)
            if event['halt']:
                return (0,0),{},event
            answer = event['answer']
            self.intent = answer.get('intent')
            self.stage = phase
            if direct:
                self.actions = [(a['v'],a['w']) for a in answer['actions'] for _ in range(round(2*a['duration']))]
            elif coop:
                self.goal = answer['goal']
                self.next_call = t + (1 if self.intent=='stop' else 3)
        if direct:
            cmd = self.actions.pop(0)
            pred = dict(v=cmd[0],w=cmd[1])
        else:
            if coop:
                match.update(default_goal=default,goal=self.goal,target=str(self.bank[self.goal]))
            pred = self.predict(views[0],match['target'])
            cmd = (pred['v'],pred['w'])
            if coop and self.intent == 'stop':
                cmd = (0,0)
            elif coop and self.intent == 'slow':
                cmd = tuple(v*.5 for v in cmd)
        pred['intent'] = self.intent
        self.history.append(dict(t=t,intent=self.intent,cmd=cmd,measured=measured))
        return cmd,pred,event
