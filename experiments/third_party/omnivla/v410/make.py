from pxr import Usd,UsdGeom,UsdPhysics,Gf,Vt
import json,math,random
from pathlib import Path
base=Path('/workspace/nav-platform/data/qa/v8_multilayout_bc_vs_correction_nt4d5xu5/C/scene_input/sim_scene/scene.usd').resolve()
for L,edges,a,b,head in [('D',[-13,-9,-5,-1,3,7,11],-9,13,4.6),('E',[-11,-6.7,-2.4,2.1,6.6,11],-7,18,5.1),('F',[-12,-8.3,-3.2,1,6.2,10],-8,16,3.55),('G',[-10,-6,-1.4,3,7,11],-6,14,4.3)]:
 root=Path('scenes')/L/'scene_input';p=root/'sim_scene';p.mkdir(parents=True,exist_ok=True)
 f=p/'scene.usd'
 if f.exists():continue
 rng=random.Random(410+ord(L))
 s=Usd.Stage.CreateNew(str(f));s.GetRootLayer().subLayerPaths=[str(base)]
 s.SetDefaultPrim(s.GetPrimAtPath('/World'))
 for q in list(s.GetDefaultPrim().GetChildren()):
  if q.GetName() not in ['Ground','FarmLooks','FieldDetails','Sun','Sky','Looks']:q.SetActive(False)
 s.GetPrimAtPath('/World/FieldDetails/Structures').SetActive(False)
 s.GetPrimAtPath('/World/Sun').GetAttribute('inputs:intensity').Set(650. if L=='E' else 1900.)
 s.GetPrimAtPath('/World/Sky').GetAttribute('inputs:color').Set(Gf.Vec3f(*((.75,.82,1) if L=='E' else (1,.97,.9))))
 obs=[]
 def box(k,x,y,z,w,l,h,color):
  c=UsdGeom.Cube.Define(s,'/World/'+k);c.CreateSizeAttr(1.);c.AddTranslateOp().Set((x,y,z));c.AddScaleOp().Set((w,l,h));c.CreateDisplayColorAttr([color])
  if k!='TestGround':UsdPhysics.CollisionAPI.Apply(c.GetPrim())
  if k.startswith('Barriers'):obs.append(dict(id=k.split('/')[-1]))
 soil=s.GetPrimAtPath('/World/Ground/SoilBase');soil.GetAttribute('points').Set([(x,y,0.) for x,y,z in soil.GetAttribute('points').Get()])
 UsdGeom.Imageable(s.GetPrimAtPath('/World/Ground')).MakeInvisible()
 box('TestGround',0,0,-.1,100,100,.2,(.19,.22,.086) if L=='E' else (.29,.19,.095))
 pts=[];idx=[];sc=[]
 for i,x in enumerate(edges):
  box('Barriers/row'+str(i),x,(a+b)/2,.34,.16,b-a,.68,(.28,.17,.08))
  y=a+.24
  while y<b:
   pts.append((x+(rng.uniform(-.32,.32) if L=='F' else 0),y,.01));idx.append(rng.choice([7,8,9] if L=='E' else [3,4,5,6]))
   sc.append((rng.uniform(.42,.55) if L=='E' else rng.uniform(.88,1.12),)*3);y+=rng.uniform(1.9,3.3) if L=='F' else 2.48
 for i,y in enumerate([a-head,b+head]):box('Barriers/end'+str(i),0,y,.45,38,.14,.9,(.39,.28,.17))
 q=UsdGeom.PointInstancer(s.GetPrimAtPath('/World/FieldDetails/Planting'))
 q.GetPositionsAttr().Set(pts);q.GetScalesAttr().Set(sc);q.GetProtoIndicesAttr().Set(idx);q.GetOrientationsAttr().Set([Gf.Quath(1)]*len(pts));q.GetExtentAttr().Set([(-25,-25,-1),(25,30,20)])
 tasks=[dict(lane_id='lane_%02d'%i,task_type='follow_lane',spawn=[(x+y)/2,a,math.pi/2],goal=[(x+y)/2,b,math.pi/2]) for i,(x,y) in enumerate(zip(edges,edges[1:]),1)]
 meta=dict(schema_version=1,scene_id='v410_'+L,base_layout_id='custom_'+L,navigation=dict(tasks=tasks,spawn=tasks[2]['spawn']),obstacles=obs,head=head,edges=edges)
 (p/'metadata.json').write_text(json.dumps(meta));(p/'tasks.json').write_text(json.dumps(dict(tasks=tasks)));(root/'colliders.json').write_text('{}')
 s.GetRootLayer().Save();print(L,len(pts))
