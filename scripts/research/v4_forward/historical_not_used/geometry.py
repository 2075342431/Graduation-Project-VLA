"""独立视觉几何对照。OpenCV SIFT + RANSAC 单应，仅依赖两张前视图。
以目标图中心在当前图中的反向投影位移给出方位线索；不训练，不使用路径、速度或真值。
近似关系 tan(方位角) ~ (目标中心反投影x - 主点x)/f，f 取55度水平视场假设，仅作无量纲对照。
"""
from pathlib import Path
import json,csv,math,io
import cv2
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
src=root.parent/'v4_dataset10_ikdp8fds'
def estimate(a,b):
    g=cv2.cvtColor(np.array(a),cv2.COLOR_RGB2GRAY)
    h,w=g.shape
    sift=cv2.SIFT_create(nfeatures=1600,contrastThreshold=.018)
    ka,da=sift.detectAndCompute(g,None)
    kb,db=sift.detectAndCompute(cv2.cvtColor(np.array(b),cv2.COLOR_RGB2GRAY),None)
    if da is None or db is None or len(ka)<12 or len(kb)<12:return dict(reason='few_features',na=len(ka),nb=len(kb))
    matches=cv2.BFMatcher(cv2.NORM_L2).knnMatch(da,db,k=2)
    good=[m for m,n in matches if m.distance<.77*n.distance]
    if len(good)<10:return dict(reason='few_matches',na=len(ka),nb=len(kb),match=len(good))
    A=np.array([ka[m.queryIdx].pt for m in good],np.float64)
    B=np.array([kb[m.trainIdx].pt for m in good],np.float64)
    H,mask=cv2.findHomography(A,B,cv2.USAC_MAGSAC,3,maxIters=3000,confidence=.999)
    if H is None or int(mask.sum())<10 or abs(np.linalg.det(H))<1e-9:return dict(reason='few_inliers',match=len(good),inliers=int(mask.sum()) if mask is not None else 0)
    inv=np.linalg.inv(H)
    mm=cv2.perspectiveTransform(np.array([[[w/2,h/2]]],np.float64),inv)[0,0]
    # 俯仰差并不解释水平目标中心方位。仅登记二维投影。
    f=(w/2)/math.tan(math.radians(27.5))
    pts=A[mask[:,0]>0];spread=np.median(np.linalg.norm(pts-np.median(pts,axis=0),axis=1))
    return dict(reason='ok',match=len(good),inliers=int(mask.sum()),target_center_in_current=mm.tolist(),dx=float(mm[0]-w/2),dy=float(mm[1]-h/2),f=float(f),bearing=float(math.degrees(math.atan((mm[0]-w/2)/f))),spread=float(spread),H=H.tolist())
if __name__=='__main__':
    jobs=list(csv.DictReader((src/'v1.0/val.csv').open(encoding='utf-8-sig')))
    with (root/'geometry.jsonl').open('w') as f:
        for j in jobs:
            with np.load(j['path'],allow_pickle=False) as z:
                a=Image.open(io.BytesIO(z['current_front_jpeg'].tobytes())).convert('RGB')
                b=Image.open(io.BytesIO(z['target_front_jpeg'].tobytes())).convert('RGB')
            e=estimate(a,b)
            f.write(json.dumps(dict(file=j['file'],skill=j['skill'],**e))+'\n');f.flush()
            if len(list(root.glob('geometry.jsonl'))) and False:pass
    print('geometry done')
