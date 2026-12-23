"""Render the slow-system / safety-gate authority figure for the P2 report.

Run:  python3 -m scripts.research.v8_slow.report_architecture --out <dir>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path,
                    default=Path.home() / "桌面" / "nav-vla" / "架构报告" / "P2两行功能对照")
args = parser.parse_args()

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    try:
        font_manager.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, axs = plt.subplots(1,2,figsize=(16.6,7.9),gridspec_kw={"width_ratios":[1.02,1.18],"wspace":.05})
fig.patch.set_facecolor("#fbfbf8")
for ax in axs:
    ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")

# ---------- left: slow cognitive loop ----------
ax=axs[0]
ax.set_title("A  慢系统：事件驱动的高层认知闭环",fontsize=13,loc="left",pad=8,fontweight="bold")
def box(ax,x,y,w,h,title,body,fc,ec,tc="#263b36"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02,rounding_size=.16",
                 fc=fc,ec=ec,lw=1.4,zorder=2))
    ax.text(x+w/2,y+h-.30,title,ha="center",va="top",fontsize=10.2,fontweight="bold",color=tc,zorder=3)
    ax.text(x+w/2,y+h-.78,body,ha="center",va="top",fontsize=8.1,color="#444",linespacing=1.45,zorder=3)
box(ax,2.05,7.75,5.9,1.55,"1  理解任务","目的地 · 巡检范围 · 行序 · 停靠约束",  "#eef5f1","#8db6a6")
box(ax,2.05,5.55,5.9,1.55,"2  检索记忆","候选地标 · 停靠目标 · 通行证据",       "#eef5f1","#8db6a6")
box(ax,2.05,3.35,5.9,1.55,"3  动态决策","本地拓扑 K 条候选 → 下一技能 / 目标",  "#eef5f1","#8db6a6")
box(ax,2.05,1.15,5.9,1.55,"4  核验与调整","阶段进展 · 继续 / 补巡 / 换路",        "#eef5f1","#8db6a6")
for y0,y1 in ((7.72,7.12),(5.52,4.92),(3.32,2.72)):
    ax.add_patch(FancyArrowPatch((5.0,y0),(5.0,y1),arrowstyle="-|>",mutation_scale=18,
                 color="#5b8b78",lw=1.8,zorder=1))
# loop back
ax.add_patch(FancyArrowPatch((2.0,1.9),(.65,1.9),arrowstyle="-|>",mutation_scale=16,color="#5b8b78",lw=1.5,
             connectionstyle="arc3,rad=.0",zorder=1))
ax.add_patch(FancyArrowPatch((.65,1.9),(.65,8.5),arrowstyle="-|>",mutation_scale=16,color="#5b8b78",lw=1.5,zorder=1))
ax.add_patch(FancyArrowPatch((.65,8.5),(2.0,8.5),arrowstyle="-|>",mutation_scale=16,color="#5b8b78",lw=1.5,zorder=1))
ax.text(.85,5.15,"新指令 / 子目标完成 / 保护停车 /\n路线阻塞 / 证据冲突",fontsize=7.8,color="#3e6f5d",
        rotation=90,ha="center",va="center",linespacing=1.5)
# bottom note
ax.text(.15,.35,"慢系统输出的是“建议”，不是停车命令。\n"
        "触发事件到来时按需重新检索，不需要每帧调用 VLM。",
        fontsize=8.4,color="#6b4b2e",va="bottom",linespacing=1.5,
        bbox=dict(boxstyle="round,pad=.45",fc="#fff9ef",ec="#d8c09a",lw=.9))

# ---------- right: control and safety gate ----------
ax=axs[1]
ax.set_title("B  控制路径：上层建议 vs 下层安全门",fontsize=13,loc="left",pad=8,fontweight="bold")
def rbox(x,y,w,h,title,body,fc,ec,tc="#263b36"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02,rounding_size=.14",
                 fc=fc,ec=ec,lw=1.3,zorder=2))
    ax.text(x+w/2,y+h-.27,title,ha="center",va="top",fontsize=9.3,fontweight="bold",color=tc,zorder=3)
    ax.text(x+w/2,y+h-.66,body,ha="center",va="top",fontsize=7.8,color="#444",linespacing=1.35,zorder=3)
def arrow(a,b,color="#4f7c93",lw=1.6,rad=0,style="-|>",ls="-",z=1):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=16,color=color,lw=lw,
                 connectionstyle=f"arc3,rad={rad}",ls=ls,zorder=z))
# upper chain
rbox(.4,8.15,3.0,1.25,"VLM / DeepSeek","任务 + 记忆 + K 候选\n→ 结构化 advice JSON","#eef5f1","#8db6a6")
rbox(3.85,8.15,2.6,1.25,"Schema 校验","route_id / skill / target\n禁止 hold 字段","#eef5f1","#8db6a6")
rbox(6.9,8.15,2.7,1.25,"技能 / 目标","row_follow · turn\n· dock · transit","#eef5f1","#8db6a6")
arrow((3.42,8.78),(3.82,8.78)); arrow((6.47,8.78),(6.87,8.78))
# local chain
rbox(.4,5.55,3.0,1.35,"本地规划 / Nav2","沿选定拓扑边\n生成 cmd_vel","#eaf0f7","#86a3c0")
rbox(3.85,5.55,2.6,1.35,"cmd_vel 仲裁","唯一执行入口\n所有运动都经过","#eaf0f7","#86a3c0")
rbox(6.9,5.55,2.7,1.35,"底盘","Ranger\n速度 / 转向","#eaf0f7","#86a3c0")
arrow((7.25,8.12),(7.25,6.92)); arrow((6.47,6.22),(6.87,6.22)); arrow((3.82,6.22),(3.42,6.22))
# lidar chain
rbox(.4,2.75,3.0,1.35,"LiDAR /scan","新鲜度 ≤ 0.45 s\n前向扇区最近距离","#fdf0ee","#d9a39a","#8c352a")
rbox(3.85,2.75,2.6,1.35,"SafetyGate","stop < 0.31 m\nrelease > 0.44 m\n丢失/过期 → hold","#fdf0ee","#d9a39a","#8c352a")
arrow((3.42,3.42),(3.82,3.42),color="#b8493a",lw=2)
# gate override
arrow((5.15,4.12),(5.15,5.52),color="#c0392b",lw=2.4,style="-|>",z=4)
ax.text(5.28,4.82,"独立覆盖\n→ 零速",fontsize=7.4,color="#a33628",ha="left",va="center",linespacing=1.3)
# audit branch
rbox(6.9,2.75,2.7,1.35,"审计日志","advice / 实际下发 /\n护停与恢复时刻","#f5f2ec","#bbae96")
arrow((5.15,8.12),(5.15,7.55),color="#7f9aa9",lw=1.2,style="-",ls=(0,(3,3)))
arrow((5.15,7.92),(6.87,3.55),color="#9a8f7d",lw=1.1,style="-|>",ls=(0,(3,3)),rad=-.25)
# authority boundary
ax.plot([.25,9.75],[7.25,7.25],color="#9eb7ae",lw=1.0,ls=(0,(5,4)),zorder=1)
ax.text(.3,7.38,"上层：只能建议",fontsize=8.2,color="#4e7a69",fontweight="bold")
ax.text(.3,4.35,"下层：唯一安全权威",fontsize=8.2,color="#a33628",fontweight="bold")
ax.text(.3,.55,"关键不变量：\n"
        "① 上层任何字段都不能直接产生零速；\n"
        "② SafetyGate 不读 VLM 文本，只读 /scan；\n"
        "③ 无新鲜雷达 / 前向盲区 → 默认 hold。",
        fontsize=8.3,color="#333",va="bottom",linespacing=1.55,
        bbox=dict(boxstyle="round,pad=.45",fc="#f4f6f8",ec="#c4ccd6",lw=.9))

args.out.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out / "安全门与慢系统.png", dpi=190, facecolor="#fbfbf8")
fig.savefig(args.out / "安全门与慢系统.svg", facecolor="#fbfbf8")
print("saved", args.out)
