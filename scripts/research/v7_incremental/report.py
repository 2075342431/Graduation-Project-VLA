"""Publish an offline, image-backed report for the V7 incremental comparison."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import sys

import h5py

from dataset import ROOT, read_json

sys.path.insert(0, str(ROOT / "scripts/research/v7_retrieval"))
from report import figure, table

METHODS = {
    "old_memory": "旧记忆＋旧模型",
    "new_memory": "新记忆＋旧模型",
    "new_weights": "新记忆＋新模型",
    "pose_only": "仅位姿",
}
MODES = {
    "image": "纯图像",
    "position": "图像＋对齐位姿",
    "offset_position": "图像＋受控偏差位姿",
}
NAMES = {"north_barn": "北侧红谷仓", "irrigation": "红色灌溉罐", "supply": "蓝顶物资棚", None: "无可确认地标"}
NAMES.update({f"lane_{i}": f"{i} 号果行" for i in range(1, 6)})

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V7 果园第二轮采集与增量训练</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#131b1c;color:#e9efec;font:16px system-ui,sans-serif}
main{max-width:1250px;margin:auto;padding:28px 20px}h1{font-size:clamp(23px,4vw,37px);margin:0}
h2{font-size:21px;margin-top:0}h3{font-size:16px;margin-top:20px}.muted{color:#b9c9c0;font-size:.92rem}
section{background:#1c292b;border:1px solid #384b4b;border-radius:8px;padding:15px;margin-top:18px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:left;margin-bottom:12px}
td,th{padding:8px 10px;border-bottom:1px solid #384b4b}th{color:#b7ddc6}
details{background:#263537;border-radius:5px;margin:8px 0;padding:10px}
summary{cursor:pointer;font-weight:600}.gallery{display:grid;gap:8px;grid-template-columns:repeat(4,minmax(0,1fr))}
figure{margin:0}img{display:block;width:100%;border-radius:5px}figcaption{font-size:13px;color:#c7d1cc;margin:3px 0}
@media(max-width:800px){.gallery{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body><main>"""


def count(row, numerator, denominator):
    return f'{row.get(numerator, 0)}/{row[denominator]}'


def evaluation(title, metrics, description):
    rows = []
    for view, methods in metrics.items():
        for method, stat in methods.items():
            rows.append([
                MODES[view], METHODS[method], count(stat, "row_correct", "row_total"),
                count(stat, "row_position_within_2m", "row_total"),
                count(stat, "landmark_rank1", "landmark_total"),
                count(stat, "landmark_confirmed", "landmark_total"),
                count(stat, "absent_rejected", "absent_total"), stat.get("wrong_landmark_confirmed", 0),
            ])
    return (f"<section><h2>{title}</h2><p class='muted'>{description}</p>"
            + table(["输入条件", "对照组", "果行正确", "同一行且沿行误差≤2 m", "有目标排名第一", "有目标正确确认", "无目标拒绝",
                     "有目标时确认错对象"], rows) + "</section>")


def episode_cards(results):
    episodes = defaultdict(list)
    for record in results["test_predictions"]:
        episodes[record["episode"]].append(record)
    cards = []
    with ExitStack() as stack:
        datasets = {}

        def dataset(path):
            if path not in datasets:
                datasets[path] = stack.enter_context(h5py.File(path))["rgb_jpeg"]
            return datasets[path]

        for i, clips in enumerate(episodes.values()):
            case = clips[len(clips) // 2]
            gt = NAMES[case["expected"]]
            outcomes = case["predictions"]["image"]
            status = ", ".join(NAMES[outcomes[method][0]["place"]] for method in METHODS if method in outcomes)
            flags = " open" if i == 0 else ""
            image = [figure(dataset(case["archive"]), case["frame"], "测试实拍 · " + gt)]
            candidates = []
            for method, predicted in outcomes.items():
                best = predicted[0]
                name = NAMES[best["place"]]
                image.append(figure(dataset(best["ref_archive"]), best["ref_frame"], f"{METHODS[method]} · {name}"))
                details = results["test"]["image"][method]
                if case["kind"] == "landmark":
                    accepted = "确认" if best["score"] >= details["threshold"] else "拒绝"
                else:
                    accepted = "排名第一"
                candidates.append([METHODS[method], name, f'{best["score"]:.4f}', accepted])
            view = {"north": "朝北", "south": "朝南", "east_oblique": "东侧斜视", "west_oblique": "西侧斜视"}
            cards.append(
                f"<details{flags}><summary>{gt} · {view.get(case['view'], '困难视角')} → {status}</summary>"
                f"<p class='muted'>{case['review']}。该回合共计 {len(clips)} 个评测帧，展示中间一帧。</p>"
                f"<div class='gallery'>{''.join(image)}</div>"
                + table(["对照", "排名第一", "匹配分", "判定"], candidates) + "</details>"
            )
    return "<section><h2>新留出回合逐例对照</h2>" + "".join(cards) + "</section>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = read_json(args.out / "incremental_results.json")
    data, compact, fit = result["dataset"], result["comparison_reference_frames"], result["weights"]
    old_cutoff = result["test"]["image"]["old_memory"]["threshold"]
    groundable = [case for case in result["test_predictions"] if case["kind"] == "landmark" and case["expected"]]
    common = []
    for name in ("old_memory", "new_memory"):
        matches = (case["predictions"]["image"][name][0] for case in groundable)
        common.append(sum(match["place"] == case["expected"] and match["score"] >= old_cutoff
                          for case, match in zip(groundable, matches)))
    shared_cutoff = (
        f"两组余弦模型共用旧阈值 {old_cutoff:.6f} 时，补记忆前后各确认 "
        f"{common[0]}/{len(groundable)} 和 {common[1]}/{len(groundable)}。"
    )
    parts = [
        PAGE,
        "<h1>V7 A · 第二轮观测与地点匹配增量训练</h1>",
        f'<p class="muted">{data["episodes"]} 个独立短回合 · {data["captured_rgb_frames"]} 帧同步 RGB · '
        f'{data["captured_lidar_points"]:,} 个三维回波点 · {fit["input_dims"]} → {fit["projected_dims"]} 维线性度量</p>',
        '<section><h2>采集与划分</h2>',
        table(["用途", "双向果行", "多视角地标", "无可确认地标"], [
            [label, set_counts["row"], set_counts["landmark"], set_counts["negative"]]
            for label, set_counts in zip(("训练与记忆补充", "校准", "评测"), data["by_split"].values())
        ]),
        f'<p class="muted">冻结原始 842 帧。地点对照使用其中 {compact["old"]} 个已标注候选帧，'
        f'增补 {compact["added"]} 个核对或位姿标注过的参考帧。无目标样本仅用于训练和拒绝评估。'
        f'轻量权重在冻结图像编码器特征上训练，保留 {data["expert_action_episodes"]} 个独立的训练用脚本专家短段。</p>',
        f'<p class="muted">剔除近重复后保留 {data["calibration_eligible_frames"]} 张校准帧。'
        f'可见地标覆盖北侧红谷仓、红色灌溉罐、蓝顶物资棚，另有无可确认目标样本。</p>',
        '</section>',
        evaluation("本轮留出回合", result["test"],
                   "果行和地标分别排名。地标拒绝阈值从独立校准回合得出。"
                   "定位对照以地图对齐仿真里程计为基准，叠加每回合固定的横向 2.65 m、纵向 0.75 m 与航向 14° 偏差。"
                   + shared_cutoff),
        evaluation("上一轮冻结回归集", result["old_regression"],
                   "沿用上一阶段冻结的 19 个回合中间帧，使用本轮校准协议，检查更新后是否影响已有视角。"),
        episode_cards(result),
    ]
    (args.out / "v7-incremental-memory-review.html").write_text(
        "".join(parts) + "</main></body></html>", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
