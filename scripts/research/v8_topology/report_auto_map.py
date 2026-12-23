"""Render the automated-topology / K-candidate figure for the P2 report.

Geometry comes from audited fixtures, not from a hand-written edge table:

    fixtures/p2_geometry.json      survey landmarks, row guards, excluded corridor
    fixtures/baseline_colliders.json  scene collider footprints
    fixtures/visual.json           measured obstacle boxes

Run:  python3 -m scripts.research.v8_topology.report_auto_map --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from v8_topology.freespace import FreeSpace, footprints
from v8_topology.topology import Topology, prune_spurs, thin  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=HERE / "fixtures")
parser.add_argument("--out", type=Path,
                    default=Path.home() / "桌面" / "nav-vla" / "架构报告" / "P2两行功能对照")
args = parser.parse_args()

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    try: font_manager.fontManager.addfont(f)
    except Exception: pass
plt.rcParams["font.family"]=["Noto Sans CJK JP","Noto Sans CJK SC","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False

p=json.load(open(args.data/"p2_geometry.json"))
coll=json.load(open(args.data/"baseline_colliders.json"))
vis=json.load(open(args.data/"visual.json"))["boxes"]
survey=p["survey"]; excl=survey["excluded_west_corridor"]; lms=survey["landmarks"]
rects=footprints(coll,vis,excl)
BOUNDS=((-25.,-33.),(23.,31.))
SPAWN=(-14.13,-24.8); GOAL=(-8.95,23.3); STOP=(-.73,21.86)
scope=[(-16.5,-27.5,-8,-5),(-10.5,-7.5,-3.9,19.2),(-10.8,15.5,-.5,23.9),(-9.6,21.8,-4,24.3)]

survey=p["survey"]; excl=survey["excluded_west_corridor"]; lms=survey["landmarks"]
rects=footprints(coll,vis,excl)
BOUNDS=((-25.,-33.),(23.,31.))
SPAWN=(-14.13,-24.8); GOAL=(-8.95,23.3); STOP=(-.73,21.86)
scope=[(-16.5,-27.5,-8,-5),(-10.5,-7.5,-3.9,19.2),(-10.8,15.5,-.5,23.9),(-9.6,21.8,-4,24.3)]

fs=FreeSpace(rects,BOUNDS,res=.10,radius=.90)
tp=Topology.build(fs,radius=.90,spur_m=1.2)
routes=tp.alternatives(SPAWN,GOAL,k=5)
fs2=FreeSpace(rects,BOUNDS,res=.10,radius=.90,scope=scope)
tp2=Topology.build(fs2,radius=.90,spur_m=1.2)
route2=tp2.route(SPAWN,GOAL)

cols=["#176b4d","#d08a2e","#8a5bb0","#c44536","#2d6fa3"]
names=["A0 主路","A1 行2直上","A2 西绕","A3 西外围","A4 南外围"]

def deco(ax, xlim, ylim, title, rows=True, labels=True, alpha=1.0):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.grid(alpha=.12,lw=.5)
    ax.set_xlabel("x / m",fontsize=8); ax.set_ylabel("y / m",fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title,fontsize=10.2,loc="left",pad=6)
    if labels:
        for k,b in lms.items():
            ax.add_patch(Rectangle((b["solid_bounds"][0],b["solid_bounds"][1]),
                b["solid_bounds"][3]-b["solid_bounds"][0],b["solid_bounds"][4]-b["solid_bounds"][1],
                fc="#f3eee5",ec="#b7a58c",lw=.8,zorder=0,alpha=.8))
            ax.text((b["solid_bounds"][0]+b["solid_bounds"][3])/2,
                    (b["solid_bounds"][1]+b["solid_bounds"][4])/2,k,ha="center",va="center",
                    fontsize=7,color="#8a7358",zorder=1)
    if rows:
        for g in p["guards"]:
            ax.plot([g[0],g[2]],[g[1],g[3]],color="#c9cfc2",lw=1.2,zorder=1,alpha=.8)
        for x,i in zip([-11.3,-7.2,-3.1,3.1,7.2,11.3],range(1,7)):
            if xlim[0] < x < xlim[1] and ylim[0] < -10 < ylim[1]:
                ax.text(x,-10.5,f"行{i}",ha="center",va="top",fontsize=6.8,color="#8b927f")
    ax.add_patch(Rectangle((excl[0],excl[1]),excl[2]-excl[0],excl[3]-excl[1],
                 fc="#f7dede",ec="#c98a8a",lw=.9,ls=(0,(4,4)),alpha=.45,zorder=1))

fig=plt.figure(figsize=(18.2,13.0),facecolor="#fbfbf8")
gs=fig.add_gridspec(2,2,width_ratios=[1.22,1.0],height_ratios=[1.0,.86],hspace=.20,wspace=.12,
                    left=.045,right=.975,top=.945,bottom=.055)

# ---------------- A full field ----------------
ax=fig.add_subplot(gs[0,0])
deco(ax,(-24.5,21.5),(-32.5,29.5),"A  自由空间 A* → 自动拓扑：全场几何层（无手写边表）")
# free space + occupancy
free=(fs.dist>=.90)
ax.imshow(np.where(free,1,np.nan),extent=(fs.xs[0],fs.xs[-1],fs.ys[0],fs.ys[-1]),origin="lower",
          cmap=matplotlib.colors.ListedColormap(["#edf5ec"]),alpha=.75,zorder=0,interpolation="nearest")
# obstacles
for a,b,c,d in rects:
    ax.add_patch(Rectangle((min(a,c),min(b,d)),abs(c-a),abs(d-b),fc="#d9d5cb",ec="none",alpha=.85,zorder=1))
# skeleton
mask=fs.dist>=.90
skel=prune_spurs(thin(mask),12)
yy,xx=np.nonzero(skel)
ax.scatter(fs.xs[xx],fs.ys[yy],s=.35,c="#80a8b8",alpha=.55,lw=0,zorder=2,rasterized=True)
# junctions
jx=[];jy=[]
for n in tp.junctions():
    P=tp.nodes[n]
    if -24.5<P[0]<21.5 and -32.5<P[1]<29.5:
        jx.append(P[0]);jy.append(P[1])
ax.scatter(jx,jy,s=5,c="#5c7c89",alpha=.7,lw=0,zorder=3)
# fence
ax.plot([-6.85,20.32],[24.35,24.35],color="#a98c5f",lw=4,solid_capstyle="butt",zorder=4)
ax.plot([-6.85,-6.85],[22.8,25.6],color="#8d7550",lw=1.2,ls=":",zorder=4)
# routes
for i,r in enumerate(routes):
    xy=r["xy"]
    ax.plot(xy[:,0],xy[:,1],color=cols[i],lw=(3.4 if i==0 else 1.8),
            ls="-" if i==0 else (0,(5,3)),alpha=.95 if i==0 else .8,zorder=6-i*.2,
            solid_capstyle="round",label=f"{names[i]}  {r['length']:.1f} m")
# divergence
for n in (131,115,17):
    P=tp.nodes[n]; ax.plot(*P,"o",ms=5,mfc="white",mec="#3b3b3b",mew=1,zorder=8)
# points
ax.plot(*SPAWN,"o",ms=8,mfc="#496a9a",mec="white",mew=1.2,zorder=9)
ax.text(SPAWN[0]-.8,SPAWN[1]-1.7,"起点/车库",fontsize=7.5,color="#3d5a83",ha="left")
ax.plot(*STOP,"X",ms=9,color="#c0392b",zorder=9)
ax.plot(*GOAL,"*",ms=14,color="#176b4d",zorder=9)
ax.text(GOAL[0]-.6,GOAL[1]+1.4,"谷仓泊位",fontsize=7.5,color="#176b4d",ha="right")
ax.legend(loc="lower right",fontsize=7.2,frameon=True,facecolor="white",edgecolor="#d5d5d0",ncol=1)
ax.text(-23.8,27.6,f"自由空间骨架：{len(tp.nodes)} 节点 / {len(tp.edges)} 边 / {len(tp.junctions())} 岔口\n"
        f"主路 {routes[0]['length']:.1f} m，净空 {routes[0]['clearance']:.2f} m；K={len(routes)} 条候选",
        fontsize=7.8,color="#2f4f4f",va="top",ha="left",linespacing=1.45,
        bbox=dict(boxstyle="round,pad=.45",fc="white",ec="#c9d5d2",lw=.8,alpha=.92),zorder=10)

# ---------------- B zoom ----------------
az=fig.add_subplot(gs[0,1])
deco(az,(-18.5,2.0),(13.0,28.5),"B  北侧地头放大：K=5 候选在哪里分叉",rows=False)
# skeleton
m=(fs.xs[None,:]>= -18.5)&(fs.xs[None,:]<=2)&(fs.ys[:,None]>=13)&(fs.ys[:,None]<=28.5)
ys,xs=np.nonzero(skel&m)
az.scatter(fs.xs[xs],fs.ys[ys],s=.6,c="#8fb3c1",alpha=.7,lw=0,zorder=2)
for i,r in enumerate(routes):
    xy=r["xy"]; keep=(xy[:,0]>=-18.5)&(xy[:,0]<=2)&(xy[:,1]>=13)&(xy[:,1]<=28.5)
    # split on contiguous mask to avoid joining across gaps
    idx=np.flatnonzero(keep); splits=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1) if len(idx) else []
    for s in splits:
        ax2=az.plot(xy[s,0],xy[s,1],color=cols[i],lw=(3.6 if i==0 else 2.1),
                    ls="-" if i==0 else (0,(5,3)),alpha=.97 if i==0 else .85,zorder=6-i*.2,
                    solid_capstyle="round")[0]
    # label near top-left approach
    cand=xy[(xy[:,1]>20.8)&(xy[:,1]<24.3)&(xy[:,0]>-17)&(xy[:,0]<0)]
    if len(cand):
        q=cand[len(cand)//2]
        az.text(q[0],q[1]+.35,names[i].split()[0],fontsize=7,color=cols[i],ha="center",va="bottom",fontweight="bold",zorder=9)
# fence
az.plot([-6.85,20.32],[24.35,24.35],color="#a98c5f",lw=5,solid_capstyle="butt",zorder=4)
az.plot([-6.85,-6.85],[22.7,25.7],color="#8d7550",lw=1.3,ls=":",zorder=4)
az.annotate("栅栏西端 x=-6.85\n所有可行路线都要绕过端头",(-6.85,24.3),xytext=(-4.8,26.6),
            fontsize=7.3,color="#7c6848",ha="left",va="center",linespacing=1.4,
            arrowprops=dict(arrowstyle="->",color="#8d7550",lw=.8),zorder=10)
az.plot(*STOP,"X",ms=10,color="#c0392b",zorder=9)
az.text(STOP[0]+.45,STOP[1]-.5,"护停点",fontsize=7,color="#c0392b")
az.plot(*GOAL,"*",ms=15,color="#176b4d",zorder=9)
az.text(GOAL[0]-.4,GOAL[1]+.7,"泊位",fontsize=7,color="#176b4d",ha="right")
# divergence nodes
for n,lab,off in ((131,"D1",(.15,.45)),(115,"D2",(-.2,.5))):
    P=tp.nodes[n]; az.plot(*P,"o",ms=6,mfc="white",mec="#333",mew=1,zorder=10)
    az.text(P[0]+off[0],P[1]+off[1],lab,fontsize=7,color="#333",fontweight="bold",zorder=10)
az.text(-18.1,27.9,"D1 (-7.5, 21.5)：A1 沿行2直上，几何可行但未覆盖行1\n"
        "D2 (-9.1, 18.6)：A0/A2 在此向西绕端头，A3/A4 从外围绕行",
        fontsize=6.9,color="#3b3b3b",va="top",linespacing=1.5,
        bbox=dict(boxstyle="round,pad=.4",fc="white",ec="#d8d8d0",lw=.7,alpha=.9),zorder=11)

# ---------------- C scoped ----------------
ac=fig.add_subplot(gs[1,0])
deco(ac,(-24.5,21.5),(-32.5,29.5),"C  任务 scope 过滤后：两行巡检走廊 → K=1",labels=False)
ac.imshow(np.where(fs2.dist>=.90,1,np.nan),extent=(fs2.xs[0],fs2.xs[-1],fs2.ys[0],fs2.ys[-1]),
          origin="lower",cmap=matplotlib.colors.ListedColormap(["#e8f2e8"]),alpha=.75,zorder=0,
          interpolation="nearest")
for s in scope:
    ac.add_patch(Rectangle((s[0],s[1]),s[2]-s[0],s[3]-s[1],fc="none",ec="#4c8a63",lw=1.2,ls=(0,(4,3)),zorder=2))
xy=route2["xy"]
ac.plot(xy[:,0],xy[:,1],color="#176b4d",lw=4,solid_capstyle="round",zorder=6)
ac.plot(*SPAWN,"o",ms=7,mfc="#496a9a",mec="white",mew=1,zorder=9)
ac.plot(*GOAL,"*",ms=14,color="#176b4d",zorder=9)
ac.plot(*STOP,"X",ms=9,color="#c0392b",zorder=9)
ac.text(-23.5,27.6,f"scope 内骨架：{len(tp2.nodes)} 节点 / {len(tp2.edges)} 边 / {len(tp2.junctions())} 岔口\n"
        f"唯一可行路 {route2['length']:.1f} m，净空 {route2['clearance']:.2f} m，K=1\n"
        "两行巡检走廊几何上只有一条连续通路——这是任务约束的结果，不是 A* 失败。",
        fontsize=7.6,color="#2f4f4f",va="top",linespacing=1.5,
        bbox=dict(boxstyle="round,pad=.42",fc="white",ec="#c9d5c9",lw=.8,alpha=.94),zorder=10)
ac.annotate("北侧端头：单一绕行通道",(-10.2,20.8),xytext=(-17.8,17.0),fontsize=7,color="#8a5a2b",
            arrowprops=dict(arrowstyle="->",color="#8a5a2b",lw=.8),zorder=10)

# ---------------- D hierarchy text ----------------
at=fig.add_subplot(gs[1,1]); at.axis("off")
at.set_xlim(0,1); at.set_ylim(0,1)
at.text(.02,.97,"D  分层职责：不要让慢系统当‘核验门禁’",fontsize=10.5,fontweight="bold",va="top")
blocks=[
 ("几何层（快、确定性）","A* + 距离场 + 骨架细化\n→ 自由空间、边、岔口、K 条候选"),
 ("任务层（约束）","巡检行序、覆盖范围、停靠点\n→ scope 过滤，把不可用分支剔掉"),
 ("慢系统（VLM/DeepSeek）","理解任务 / 检索记忆 / 选下一技能\n→ 在 K 条候选中给结构化建议"),
 ("安全门（下层、独立）","订阅 /scan，按前向净空/时延\n→ 唯一有权发保护停车的层"),
]
y=.84
for head,body in blocks:
    at.add_patch(FancyBboxPatch((.03,y-.135),.94,.125,boxstyle="round,pad=.012,rounding_size=.012",
                 fc="#f6f8f7" if "安全" not in head else "#fdf0ee",
                 ec="#b9c9c4" if "安全" not in head else "#d9a39a",lw=1,zorder=1))
    at.text(.06,y-.035,head,fontsize=8.8,fontweight="bold",color="#23453c" if "安全" not in head else "#9c3b2e",va="top")
    at.text(.06,y-.078,body,fontsize=7.5,color="#444",va="top",linespacing=1.35)
    y-=.165
at.text(.03,.03,"关键规则：云端输出只能写进 advice / 审计日志；\n"
        "任何 obstacle=可见 / 目标不一致 都不得直接产生 hold。\n"
        "hold 只能由本地 SafetyGate 依据新鲜 /scan 触发。",
        fontsize=8.1,color="#7a2e23",va="bottom",linespacing=1.5,
        bbox=dict(boxstyle="round,pad=.5",fc="#fff7f5",ec="#e2b4ab",lw=.8))

args.out.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out/"自动拓扑与K路筛选.png",dpi=170,facecolor="#fbfbf8")
fig.savefig(args.out/"自动拓扑与K路筛选.svg",facecolor="#fbfbf8")
print("saved",len(tp.nodes),len(tp.edges),len(routes),len(tp2.edges),route2["length"])
