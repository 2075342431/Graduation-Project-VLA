"""将离线检索分项结果导出为可检查候选图像的本地 HTML。"""

import argparse
import base64
import html
from io import BytesIO
import json
from pathlib import Path

import h5py
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "configs/tasks/research/v7_a_memory_retrieval_v1.json"
METHODS = {
    "image":"纯图像",
    "text_image":"文字候选＋图像",
    "text_image_pose":"文字候选＋图像＋位姿",
    "pose":"仅位姿",
}


def thumbnail(dataset, index):
    raw=dataset[index].tobytes()
    with Image.open(BytesIO(raw)) as image:
        image.thumbnail((320,180),Image.Resampling.LANCZOS)
        buf=BytesIO()
        image.save(buf,format="JPEG",quality=76)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def row(cells,head=False):
    tag="th" if head else "td"
    return "<tr>"+"".join(f"<{tag}>{html.escape(str(cell))}</{tag}>" for cell in cells)+"</tr>"


def table(head, rows):
    return "<div class='scroll'><table><thead>"+row(head,True)+"</thead><tbody>"+"".join(map(row,rows))+"</tbody></table></div>"


def figure(dataset,i,caption):
    label=html.escape(str(caption))
    return (f'<figure><img src="data:image/jpeg;base64,{thumbnail(dataset,i)}" alt="{label}" '
            f'loading="lazy"><figcaption>{label}</figcaption></figure>')


def clip_card(case,names,ref,query,is_row,thresholds=None,open_by_default=False):
    expected=names.get(case["expected"],"无索引地标")
    methods=case["methods"]
    order=("image","pose","text_image_pose") if is_row else ("image","text_image","text_image_pose")
    chosen=methods["text_image_pose"][0]
    caption=f'{case["view"]} · {expected}'
    flag=names.get(chosen["place"],chosen["place"])
    if not chosen.get("accepted",True):
        flag="未确认"
    items=[figure(query,case["frame"],"独立查询帧 · "+caption)]
    values=[]
    for mode in order:
        best=methods[mode][0]
        label=names[best["place"]]
        decision=label if best.get("accepted",True) else "未确认"
        method_name="图像＋位姿" if is_row and mode=="text_image_pose" else METHODS[mode]
        cutoff = thresholds[mode]["threshold"] if thresholds is not None else None
        values.append([method_name,label,f'{best["visual_cosine"]:.3f}',f'{best["score"]:.3f}',
                       f"{cutoff:.3f}" if cutoff is not None else "—",decision])
        items.append(figure(ref,best["reference_frame"],f'{method_name} · 记忆帧 {best["reference_frame"]} · {label}'))
    options = "、".join(names[k] for k in case.get("lexical_candidates", []))
    note=(f'检索语句「{case["text_query"]}」，文字候选为{options}'
          if not is_row else "文字「果树通道」保留五条候选果行")
    open_attribute = " open" if open_by_default else ""
    return (f"<details{open_attribute}><summary>{html.escape(caption)} → {html.escape(flag)}</summary>"
            f"<p class='muted'>{html.escape(note)}</p><div class='gallery'>{''.join(items)}</div>"
            +table(["判定方式","排名第一","图像余弦","排序分","确认阈值","最终判定"],values)+"</details>")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    spec=json.loads(SPEC.read_text(encoding="utf-8"))
    metrics=json.loads((args.out/"retrieval_results.json").read_text(encoding="utf-8"))
    names={name:v["name_zh"] for name,v in spec["landmarks"].items()}
    names.update({f"lane_{index}":f"{index} 号果行" for index in range(1,6)})
    text_rows=[]
    abridge=lambda matches:"、".join(names.get(k,k) for k in matches) or "无候选"
    for item in metrics["text_cases"]:
        text_rows.append([item["text"],abridge(item["expected"]),abridge(item["curated"]["candidates"]),
                          abridge(item["auto_caption"]["candidates"])])
    text_totals=[]
    for key,label in [("curated","核对后的词条"),("auto_caption","模型原始图像描述")]:
        c=metrics["text"][key]
        text_totals.append([label,f'{c["unique_recalled"]}/{c["unique_total"]}',
            f'{c["ambiguous_exact"]}/{c["ambiguous_total"]}',f'{c["unindexed_rejected"]}/{c["unindexed_total"]}'])
    match=[]
    for method,c in metrics["landmark_matching"].items():
        match.append([METHODS[method],f'{c["rank1_correct"]}/{c["positive_total"]}',
                      f'{c["confirmed_correct"]}/{c["positive_total"]}',
                      f'{c["negative_rejected"]}/{c["negative_total"]}',c["confirmed_wrong"]])
    rows=[]
    for method,c in metrics["row_matching"].items():
        label="图像＋位姿" if method=="text_image_pose" else METHODS[method]
        rows.append([label,f'{c["rank1_correct"]}/{c["positive_total"]}',
            *[f'{c["by_view"][v]["rank1_correct"]}/{c["by_view"][v]["positive_total"]}' for v in ("向北","向南")],
            c["positive_total"]-c["rank1_correct"]])
    contents=[
        f'<h1>V7 A 文本召回与图像匹配对照</h1><p class="muted">{metrics["reference_frames"]} 帧探索记忆 · '
        f'{metrics["model_caption_count"]} 条模型描述 · {metrics["calibration_clips"]} 条校准回合 · '
        f'{metrics["heldout_landmark_clips"]+metrics["heldout_row_clips"]} 条独立测试回合</p>',
        '<section><h2>文字召回</h2>',
        '<p class="muted">使用相同的词表做关键词匹配。原始图像描述来自 22 张人工核对过归属的地标参考帧。果行歧义使用共用词条。</p>',
        table(["文本来源","唯一目标召回","歧义候选完整","未索引拒绝"],text_totals),
        table(["检索句","标注候选","核对后的词条","模型图像描述"],text_rows),'</section>',
        '<section><h2>现场地标确认</h2>',
        table(["对照","有目标排名第一","有目标确认正确","无索引目标拒绝","有目标但确认错地标"],match),
        '<p class="muted">确认阈值使用独立校准回合。前方没有可识别的索引地标时应当拒绝确认。红色设施先召回谷仓和灌溉罐，再按现场图像排序。</p>',
    ]
    with h5py.File(args.reference,"r") as reference,h5py.File(args.out/"holdout.h5","r") as holdout:
        ref,query=reference["rgb_jpeg"],holdout["rgb_jpeg"]
        contents.extend(
            clip_card(case,names,ref,query,False,metrics["landmark_matching"],i==0)
            for i,case in enumerate(metrics["landmark_cases"])
        )
        contents.extend(["</section><section><h2>相似果行与正反方向</h2>",
            table(["对照","匹配正确","向北","向南","错行"],rows),
            '<p class="muted">位姿对照使用对齐到参考地图的仿真里程计，结果适用于同一布局中的已知位置条件。</p>'])
        contents.extend(clip_card(case,names,ref,query,True) for case in metrics["row_cases"])
        contents.append("</section>")
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>V7 A 文本召回与图像匹配对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#131b1c;color:#e9efec;font:16px system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:30px 20px}h1{margin:0;font-size:clamp(23px,4vw,36px)}
h2{font-size:20px;margin:0 0 12px}.muted{color:#b1c0ba;font-size:.92rem}
section{margin-top:20px;padding:16px;background:#1b2729;border:1px solid #334448;border-radius:9px}
.scroll{overflow:auto;margin-bottom:12px}table{width:100%;border-collapse:collapse;text-align:left}
td,th{padding:8px 9px;border-bottom:1px solid #334448}th{color:#b7d9c6}details{margin-top:8px;border-radius:5px;background:#202f32;padding:10px}
summary{cursor:pointer;font-weight:600}.gallery{display:grid;gap:8px;grid-template-columns:repeat(4,minmax(0,1fr))}
figure{margin:0}img{width:100%;display:block;border-radius:5px}figcaption{font-size:13px;margin:3px 0 6px;color:#c9d3cf}
@media(max-width:800px){.gallery{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body><main>"""+"".join(contents)+"</main></body></html>"
    (args.out/"v7-memory-retrieval-review.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    main()
