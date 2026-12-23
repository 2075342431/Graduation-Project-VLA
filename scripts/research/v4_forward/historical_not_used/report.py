"""生成本地中文报告所需图片、示例和离线数据。只读取本次输出与上一轮冻结预测。"""
from pathlib import Path
import cv2,numpy as np,json,csv,math,statistics as st,shutil,zipfile,hashlib,html
from PIL import Image,ImageOps,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
local=Path('/home/kk/桌面/nav-vla/回放/V4大集合')
local=root/'report'
local.mkdir(exist_ok=True)
m=json.loads((root/'metrics.json').read_text())
def readjsonl(name):return [json.loads(l) for l in (root/name).read_text().splitlines()]
old=[r for r in map(json.loads,open(root.parent/'v4_dataset10_ikdp8fds/predictions.jsonl')) if r['goal']=='short']
for k in ['base','lora']:
    a=[r for r in old if r['model']==k]
    m['metrics'][k+'__legacy']=dict(all=dict(n=514,cmdL=sum(r['decoder']['w']>.02 for r in a),cmdR=sum(r['decoder']['w']<-.02 for r in a),cmdS=sum(abs(r['decoder']['w'])<=.02 for r in a),ade=st.mean(st.mean(math.dist(x[:2],y[:2])*.1 for x,y in zip(r['truth'],r['pred'])) for r in a),fde=st.mean(math.dist(r['truth'][7][:2],r['pred'][7][:2])*.1 for r in a),x8=st.mean(r['pred'][7][0]/10 for r in a),y5=st.mean(r['pred'][4][1]/10 for r in a),ty5=st.mean(r['truth'][4][1]/10 for r in a),dy5=st.mean((r['pred'][4][1]-r['truth'][4][1])/10 for r in a),w=st.mean(r['decoder']['w'] for r in a),L=0,Rn=109,R=sum(r['truth'][4][1]/10<-.05 and r['decoder']['w']<-.02 for r in a),Rn2=80,straightN=325,straightS=0,strong=sum(abs(r['decoder']['w'])>.02 for r in a),tx8=st.mean(r['truth'][7][0]/10 for r in a),y8=st.mean(r['pred'][7][1]/10 for r in a),ty8=st.mean(r['truth'][7][1]/10 for r in a)))
# 额外 goal 及当前图替代对照从 JSONL 或 metrics 统计；标签沿用右负左正。
m['geometry']=stats=dict(n=514)
geo=readjsonl('geometry.jsonl');ok=[x for x in geo if x['reason']=='ok']
stats.update(ok=len(ok),okpct=round(100*len(ok)/514,1),median_inliers=st.median(x['inliers'] for x in ok),matches=dict(sorted(__import__('collections').Counter(x['reason'] for x in geo).items())),meddx=st.median(x['dx'] for x in ok),meddy=st.median(x['dy'] for x in ok),tiny=sum(abs(x['dx'])<5 for x in ok))
truthval={r['file']:r for r in csv.DictReader(open(root.parent/'v4_dataset10_ikdp8fds/v1.0/val.csv',encoding='utf-8-sig'))}
turn_geo=[(float(x['bearing']),float(truthval[x['file']]['cmd_y'])) for x in ok if abs(float(truthval[x['file']]['cmd_y']))>.02];stats['turn_direction']=dict(n=len(turn_geo),agree=sum(a*b>0 for a,b in turn_geo))
for label,threshold in []:
    val={(float(x['bearing']),float(truthval[x['file']]['cmd_y'])) for x in ok if abs(float(truthval[x['file']]['cmd_y']))>threshold}
    stats[label]=dict(n=len(val),agree=sum(a*b>0 for a,b in val))
# 用于呈现保存下来的例子，所有原始预测仍保留全文。
recs={}
for r in readjsonl('diagnosis.jsonl'):recs[(r['change'],r['model'],r['file'])]=r
pr={}
for name in ['base','lora']:
    for p in (root/name).glob('*.json'):
        pr[(name,p.stem)]=json.loads(p.read_text())
oldtruth={r['file']:r for r in old if r['goal']=='short' and r['model']=='base'}
oldp={r['file']:r for r in old if r['goal']=='short' and r['model']=='base'}
oldl={r['file']:r for r in old if r['goal']=='short' and r['model']=='lora'}
def choose(skill,ref):
    a=[r for r in readjsonl('diagnosis.jsonl') if r['change']=='native' and r['model']=='base' and r['skill']==skill and r['ref5']==ref and r['paired']]
    if not a:return None
    return max(a,key=lambda r:(abs(r['ty5']),r['fde']))['file']
cases={}
for skill,ref in [('turn','L'),('turn','R'),('yaw','L'),('lat','L'),('lat','R'),('entry','R'),('combo','L'),('straight','S')]:
    name=choose(skill,ref)
    if name is None:continue
    src=root.parent/'v4_dataset10_ikdp8fds'/'v1.0'/'samples'/'val'/name
    import io
    with np.load(src,allow_pickle=False) as z:
        c=Image.open(io.BytesIO(z['current_front_jpeg'].tobytes())).convert('RGB')
        g=Image.open(io.BytesIO(z['target_front_jpeg'].tobytes())).convert('RGB')
    cases[name]=dict(skill=skill,ref=ref,native=pr[('base',name)]['native']['pred'],mirror=pr[('base',name)]['mirror']['pred'],truth=oldtruth[name]['truth'],old=oldp[name]['pred'],oldlora=oldl[name]['pred'],goal=root.parent/'v4_dataset10_ikdp8fds'/'targets'/oldtruth[name]['jpg'])
    c.save(local/(name+'.cur.jpg'),quality=95);g.save(local/(name+'.tgt.jpg'),quality=95)
    shutil.copyfile(cases[name]['goal'],local/(name+'.orig_target.jpg'))
    shutil.copyfile(root/'goals_base'/(name+'.json'),local/(name+'.goals.json'))
# 三目标净集复制数据，逐窗、逐技能合并。
for filename in ['skills.jsonl','diagnosis.jsonl','geometry.jsonl']:
    shutil.copyfile(root/filename,local/filename)
# 画图：用固定像素图例和中文标题。每个点不等距，轨迹为连线，不是等时间积分。
def charts():
    import matplotlib, os
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10})
    import subprocess
    subprocess.run(['/usr/bin/convert',str(root/'Droid.ttf'),'/tmp/forward-render2.ttf'],check=True)
    fm=__import__('matplotlib.font_manager',fromlist=['FontProperties'])
    fm.fontManager.addfont('/tmp/forward-render2.ttf')
    plt.rcParams['font.family']='Droid Sans Fallback'
    def save(fig,name):
        fig.tight_layout();fig.savefig(local/(name+'.png'),dpi=165,facecolor='white');plt.close(fig)
    tickcn=['旧提示/原版','旧提示/LoRA','原生/原版','原生/LoRA','镜像/原版','镜像平均/原版']
    fig,ax=plt.subplots(figsize=(9.8,3.5))
    order=[('base__legacy','旧提示/原版'),('lora__legacy','旧提示/旧LoRA'),('native__base','原生提示/原版'),('native__lora','原生提示/旧LoRA'),('mirror__base','左右翻转/原版'),('avg__base','翻转平均/原版')]
    vals=[m['metrics'][k]['all'] for k,_ in order];x=np.arange(len(order))
    ax.bar(x,[v['L'] for v in vals],color='#d77d60',label='左 >0.02')
    ax.bar(x,[v['cmdS'] for v in vals],bottom=[v['L'] for v in vals],color='#b8c9bd',label='近直行')
    ax.bar(x,[v['cmdR'] for v in vals],bottom=[v['L']+v['cmdS'] for v in vals],color='#5a98bc',label='右 < −0.02')

    save(fig,'directions')
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.9),sharey=True)
    for ax,(key,title) in zip(axs,[('cmd_w','旧提示'),('native__base','原生提示'),('mirror__base','镜像')]):
        a=[r for r in readjsonl('diagnosis.jsonl') if r['change']==(key.split('__')[0] if '__' in key else 'legacy') and r['model']==(key.split('__')[1] if '__' in key else 'base')]
        if not a:
            a=[dict(w=r['decoder']['w'],ty5=r['truth'][4][1]/10) for r in old if r['model']=='base']
        ax.scatter([r['ty5'] for r in a],[r['w'] for r in a],s=15,c='#17695c',alpha=.6,label='验证窗口')
        ax.axvline(0,color='#8c9e9f',lw=1);ax.axhline(0,color='#8c9e9f',lw=1)
        ax.set_xlabel('真值 y5 (m)')
    axs[0].set_ylabel('预测 w (rad/s)');save(fig,'scatter')
    fig,axs=plt.subplots(1,2,figsize=(11,3.8))
    for ax,(mod,title) in zip(axs,[('native__base','原版：方向输出不等于纠偏准确'),('mirror__base','镜像：左右偏差与幅度')]):
        keys=['L','R']
        xx=np.arange(2);w=.37
        for i,(sk,color,label) in enumerate([('L','#d77d60','应左转'),('R','#5a98bc','应右转')]):
            a=[r for r in readjsonl('diagnosis.jsonl') if r['change']==mod.split('__')[0] and r['model']=='base' and r['ref5']==sk]
            ax.bar(xx+(i-.5)*w,[sum(r['sign']==t for r in a) for t in ['L','R']],w,color=color,alpha=.65 if i==0 else .95,label=label)
        ax.set_xticks(xx,['L','R']);ax.set_ylabel('窗口数 / 514');ax.legend(frameon=False)
    save(fig,'hits')
    fig,ax=plt.subplots(figsize=(9.7,4.1));valx=np.arange(4);w=.36
    for i,(mod,lg,col) in enumerate([('native__base','原生提示/原版','#165e51'),('native__lora','原生提示/旧LoRA','#88bd93')]):
        q=m['metrics'][mod]['all'];ax.bar(valx+(i-.5)*w,[q[k] for k in ['ty8','x8','ade','fde']],w,label=lg,color=col)
    ax.set_xticks(valx,['专家 x8','预测 x8','ADE','FDE']);ax.set_title('B 组整段尺度仍未恢复（原生提示）');ax.legend(frameon=False);ax.set_xticks(valx,['专家 x8','预测 x8','ADE','FDE']);save(fig,'scale')
    fig,ax=plt.subplots(figsize=(10.3,4.4));names=['lat','yaw','combo','entry','turn','straight'];labels=names;xx=np.arange(len(names));w=.36
    for i,(sk,lg,col) in enumerate([('L','应左转命中','#cc795f'),('R','应右转命中','#5694b4')]):
        aa=[next(r for r in readjsonl('skills.jsonl') if r['change']=='native' and r['model']=='base' and r['skill']==sk) for sk in names]
        y=[(r[sk]/(r['Rn'] if sk=='L' else r['Rn2']) if (r['Rn'] if sk=='L' else r['Rn2']) else 0) for r in aa]
        ax.bar(xx+(i-.5)*w,y,w,color=col,label=lg)

    fig,ax=plt.subplots(figsize=(8,3.2))
    ax.bar(['稳定二维匹配','不足匹配/单应'], [len(ok),514-len(ok)],color=['#4e927f','#c3cbc2']);

    # 示例轨迹：左正，右负，图内 x 向右，y 向上。
    for name,c in cases.items():
        fig,axs=plt.subplots(1,2,figsize=(11,4.25),sharex=True,sharey=True)
        for ax,(title_code,title_note) in zip(axs,[('native','原生提示'),('mirror','左右翻转')]):
            for vals,label,col in [(c['truth'],'truth','#333333'),(c['old'],'old base','#b45345'),(c['native'] if title_code=='native' else c['mirror'],title_note+' 原版','#176d5d'),(c['oldlora'],'old lora','#a3974b')]:
                xs=[p[0]*.1 for p in vals];ys=[p[1]*.1 for p in vals]
                ax.plot(xs,ys,'o-',ms=3,lw=1.7,color=col,label=label)
            ax.set_title(title_code,fontsize=10);ax.set_xlabel('x forward / m');ax.grid(alpha=.2);ax.set_aspect('equal',adjustable='box')
        axs[0].set_ylabel('y left / m');axs[0].legend(frameon=False,fontsize=8)
        fig.suptitle('灰色专家路点，红色旧提示，青色原生提示，黄色旧LoRA',y=1.015)
        fig.tight_layout();fig.savefig(local/(name+'.traj.png'),dpi=170,facecolor='white');plt.close(fig)
    # 实际渲染的前视与目标图、四组轨迹叠图；保留真实分辨率。
    for name,c in cases.items():
        fig,axs=plt.subplots(1,3,figsize=(10.1,2.8))
        for ax,f in zip(axs,[name+'.cur.jpg',name+'.tgt.jpg',name+'.orig_target.jpg']):
            ax.imshow(Image.open(local/f));ax.axis('off')
        axs[0].set_title('当前前视图',fontsize=10);axs[1].set_title('四秒目标图',fontsize=10);axs[2].set_title('回合末固定目标',fontsize=10)
        fig.suptitle(name);fig.tight_layout();fig.savefig(local/(name+'.images.png'),dpi=160,facecolor='white');plt.close(fig)
charts()
# 中文报告模板，页面的数值来自可读 JSON 与原始图片。
page=(root/'template.html').read_text()
page=page.replace('__METRICS__',json.dumps(m,ensure_ascii=False,allow_nan=False)).replace('__CASES__',json.dumps({k:{a:b for a,b in v.items() if a!='goal'} for k,v in cases.items()},ensure_ascii=False)).replace('__GEOM_OK__',str(len(ok))).replace('__GEOM_DX__',f"{stats['meddx']:.2f}").replace('__REMOTE__',str(root))
assert '__' not in page.split('</script>')[0].split('<script>')[0][-1800:]
(local/'index.html').write_text(page)
# 包内只保留交付脚本、说明与图，不把链接目录复制进 zip。
with zipfile.ZipFile(local/'scripts.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in [*root.glob('*.py'),root/'README.md',root/'run.sh',root/'queue.sh',root/'template.html']:z.write(p,p.name)
# 记录输入与输出指纹；发布前读进本地文件不依赖远端。
files={}
for p in [root/'forward.py',root/'analyze.py',root/'geometry.py',root/'probe.json',root/'metrics.json',root/'hashes.sha256',root.parent/'v4_dataset10_ikdp8fds/predictions.jsonl']:
    files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
for p in [root/'metrics.json']:
    d=json.loads(p.read_text());d['geometry']=stats;d['sha256_source_forward']=files[str(root/'forward.py')];d['sha256_source_old']=files[str(root.parent/'v4_dataset10_ikdp8fds/predictions.jsonl')];d['files']=files;p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
(local/'metrics.json').write_text(json.dumps(m,ensure_ascii=False,indent=2,allow_nan=False))
(local/'cases.json').write_text(json.dumps({k:{a:b for a,b in v.items() if a!='goal'} for k,v in cases.items()},ensure_ascii=False))
(root/'report_data.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))
print('charts and data written',len(cases))
