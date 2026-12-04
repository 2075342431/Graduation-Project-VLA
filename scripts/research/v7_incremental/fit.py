"""Train a small appearance metric and compare it with the frozen cosine baseline."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import ROOT, SPEC, read_json, write_json

sys.path.insert(0, str(ROOT / "scripts/research/v7_retrieval"))
from evaluate import align_pose, lane_references, sha256, threshold

BRANCHES = ("old_memory", "new_memory", "new_weights")
VIEWS = ("image", "position", "offset_position")
DIMS = 32
NOISE = (2.65, 0.75, math.radians(14))


def load_embeddings(path):
    with np.load(path) as data:
        return data["features"], json.loads(data["metadata"].item())


def read_reference(spec):
    path = ROOT / spec["source_survey"]
    reference = ROOT / spec["frozen_retrieval"]
    features, metadata = load_embeddings(reference / "reference_embeddings.npz")
    if sha256(path) != metadata["input_sha256"]:
        raise ValueError("第一轮参考向量与冻结原始档案不一致")
    landmark_spec = read_json(ROOT / "configs/tasks/research/v7_a_memory_retrieval_v1.json")
    with h5py.File(path) as archive:
        estimate = archive["base_pose_map_xy_yaw"][:]
        truth = archive["sim_odom_pose_xy_yaw_audit"][:]
        stamps = archive["time_s"][:]
    rows = lane_references(landmark_spec, truth)
    places = {label: place["reference_frames"] for label, place in landmark_spec["landmarks"].items()}
    bank = []
    for category, groups in (("row", rows), ("landmark", places)):
        for name, indexes in groups.items():
            for number in indexes:
                index = int(number)
                bank.append({
                    "feature": features[index], "pose": estimate[index], "archive": str(path.resolve()),
                    "source_frame": index, "label": name, "category": category,
                    "group": f"old_survey_block_{int(stamps[index] // 6)}",
                    "view": "north" if math.sin(truth[index, 2]) >= 0 else "south",
                    "origin": "old", "key": f"{category}/{name}/{index}", "embedding_frame": index,
                    "embedding_archive": str((reference / "reference_embeddings.npz").resolve()),
                })
    return bank, metadata, estimate, truth


def read_current(out, metadata, estimate, truth):
    path = out / "incremental_images.h5"
    features, incoming = load_embeddings(out / "incremental_embeddings.npz")
    if incoming["checkpoint_sha256"] != metadata["checkpoint_sha256"] or incoming["input_sha256"] != sha256(path):
        raise ValueError("增量向量权重或输入档案版本不匹配")
    indexed = read_json(out / "frame_index.json")
    if len(indexed) != len(features):
        raise ValueError("抽取向量数量与冻结索引不一致")
    memory, negative, queries = [], [], {"calibration": [], "test": []}
    for item, feature in zip(indexed, features):
        if item["frame"] >= len(features):
            raise ValueError("向量索引超出范围")
        case = {
            **item, "feature": feature, "pose": align_pose(np.asarray(item["xy_yaw"]), estimate, truth),
            "archive": item["source_archive"], "origin": "new", "key": f'new/{item["frame"]}',
            "embedding_frame": item["frame"], "embedding_archive": str((out / "incremental_embeddings.npz").resolve()),
        }
        is_negative = item["category"] == "negative"
        if item["split"] == "train":
            if item.get("train_eligible"):
                (negative if is_negative else memory).append(case)
        elif item["split"] == "test" or item.get("calibration_eligible"):
            queries[item["split"]].append(case)
    return memory, negative, queries


def read_regression(spec, metadata, estimate, truth):
    previous = ROOT / spec["frozen_retrieval"]
    data = read_json(previous / "retrieval_results.json")
    archive = previous / "holdout.h5"
    features, details = load_embeddings(previous / "holdout_embeddings.npz")
    if sha256(archive) != details["input_sha256"] or details["checkpoint_sha256"] != metadata["checkpoint_sha256"]:
        raise ValueError("旧留出组与冻结向量不匹配")
    with h5py.File(archive) as heldout:
        poses = heldout["xy_yaw"][:]
    cases = []
    for category, name in (("landmark", "landmark_cases"), ("row", "row_cases")):
        for row in data[name]:
            i = row["frame"]
            cases.append({
                "episode": row["clip"], "label": row["expected"], "category": category,
                "view": {"向北": "north", "向南": "south"}.get(row["view"], row["view"]),
                "origin": "regression", "review": "上一阶段冻结留出回合",
                "archive": str(archive.resolve()), "source_frame": i, "feature": features[i],
                "pose": align_pose(poses[i], estimate, truth),
            })
    return cases


def tensor_features(records):
    return torch.tensor(np.asarray([record["feature"] for record in records]), dtype=torch.float32)


def project(matrix, center, weight):
    return F.normalize((matrix - center) @ weight.T, dim=-1)


def train_projection(bank, negatives, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    records = [*bank, *negatives]
    matrix = tensor_features(records)
    center = matrix[:len(bank)].mean(dim=0)
    layer = nn.Linear(matrix.shape[1], DIMS, bias=False)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.003, weight_decay=0.015)
    base_similarity = (matrix @ matrix.T).numpy()
    choices = []
    for i, anchor in enumerate(bank):
        positive = [j for j, ref in enumerate(bank)
                    if ref["label"] == anchor["label"] and ref["group"] != anchor["group"]]
        bidirectional = [j for j in positive if bank[j]["view"] != anchor["view"]]
        wrong = [j for j, ref in enumerate(records)
                 if (ref["category"] == anchor["category"] and ref["label"] != anchor["label"])
                 or (anchor["category"] == "landmark" and ref["category"] == "negative")]
        if positive and wrong:
            hard = sorted(wrong, key=lambda j: -base_similarity[i, j])[:12]
            choices.append((i, bidirectional or positive, positive, hard, wrong))
    if not choices:
        raise ValueError("没有跨观测组的可训练地点样本")
    negative_anchor = list(range(len(bank), len(records)))
    landmark_refs = [i for i, record in enumerate(bank) if record["category"] == "landmark"]
    first_loss, last_loss = None, None
    for epoch in range(120):
        triplets = []
        for anchor, opposite, same, hard, wrong in choices:
            triplets.extend((anchor, int(rng.choice(pos)), int(rng.choice(neg)))
                            for pos, neg in ((opposite, hard), (same, wrong)))
        a, p, n = torch.tensor(triplets).T
        optimizer.zero_grad()
        encoded = project(matrix, center, layer.weight)
        pos = (encoded[a] * encoded[p]).sum(dim=1)
        neg = (encoded[a] * encoded[n]).sum(dim=1)
        loss = F.softplus(5 * (neg - pos + 0.20)).mean() / 5
        if negative_anchor:
            similarity = encoded[negative_anchor] @ encoded[landmark_refs].T
            loss = loss + 0.18 * F.relu(similarity - 0.10).square().mean()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if epoch == 0:
            first_loss = last_loss
    return center, layer.weight.detach(), {
        "epochs": 120, "input_dims": matrix.shape[1], "projected_dims": DIMS, "seed": seed,
        "known_reference_images": len(bank), "training_distractor_images": len(negatives),
        "anchors_with_pairs": len(choices), "loss_start": first_loss, "loss_end": last_loss,
    }


def materialize_refs(bank, center, weight):
    features = tensor_features(bank)
    return (features.numpy(), project(features, center, weight).numpy(),
            np.asarray([record["pose"] for record in bank]))


def ranked(indices, appearance, bank, spatial=None):
    selected = {}
    for i in indices:
        value = float(appearance[i] if spatial is None else 0.55 * appearance[i] + 0.45 * spatial[i])
        ref = bank[i]
        name = ref["label"]
        if name not in selected or value > selected[name]["score"]:
            selected[name] = {
                "place": name, "score": value, "source": ref["origin"],
                "ref_archive": ref["archive"], "ref_frame": ref["source_frame"],
                "ref_pose_map": ref["pose"].tolist(),
            }
    return sorted(selected.values(), key=lambda item: (-item["score"], item["place"]))


def offset_for(episode, seed):
    bits = hashlib.sha256(f"{seed}/{episode}".encode()).digest()
    return np.asarray([bias if byte % 2 else -bias for byte, bias in zip(bits, NOISE)])


def run_queries(queries, bank, old_count, material, center, weight, blend, seed):
    raw, projected, location = material
    results = []
    for query in queries:
        landmark = query["category"] != "row"
        label = "landmark" if landmark else "row"
        scope = [i for i, ref in enumerate(bank) if ref["category"] == label]
        old_scope = [i for i in scope if i < old_count]
        vector = query["feature"]
        base = raw @ vector
        learned = projected @ project(torch.as_tensor(vector)[None, :], center, weight).numpy()[0]
        # Preserve the physical scale of scores when blending an angular metric into the raw cosine.
        adapted = (1 - blend) * base + blend * (0.985 + 0.015 * learned)
        candidates = ((old_scope, base), (scope, base), (scope, adapted))
        methods = {}
        offset = offset_for(query["episode"], seed)
        for view, pose in (("image", None), ("position", query["pose"]), ("offset_position", query["pose"] + offset)):
            vicinity = None
            if pose is not None:
                sigma = 9.0 if landmark else 4.5
                vicinity = np.exp(-np.linalg.norm(location[:, :2] - pose[:2], axis=1) / sigma)
                if landmark:
                    direction = (1 + np.cos(location[:, 2] - pose[2])) / 2
                    vicinity *= 0.70 + 0.30 * direction
            methods[view] = {method: ranked(idx, appearance, bank, vicinity)
                             for method, (idx, appearance) in zip(BRANCHES, candidates)}
            if vicinity is not None:
                methods[view]["pose_only"] = ranked(scope, vicinity, bank)
        results.append({
            "episode": query["episode"], "kind": label, "expected": query["label"], "view": query["view"],
            "review": query["review"], "archive": query["archive"], "frame": query["source_frame"],
            "position_offset": offset.tolist(), "pose_map": query["pose"].tolist(), "predictions": methods,
        })
    return results


def cutoffs(rows):
    output = {}
    for view in VIEWS:
        calls = [{**row, "methods": row["predictions"][view]} for row in rows if row["kind"] == "landmark"]
        output[view] = {method: threshold(calls, method) for method in calls[0]["methods"]}
    return output


def metrics(rows, thresholds):
    response = {}
    for view in VIEWS:
        response[view] = {}
        for method in rows[0]["predictions"][view]:
            cutoff = thresholds[view][method]
            counts = Counter()
            for row in rows:
                best = row["predictions"][view][method][0]
                correct = best["place"] == row["expected"]
                if row["kind"] == "row":
                    counts["row_total"] += 1
                    counts["row_correct"] += correct
                    counts["row_position_within_2m"] += correct and abs(best["ref_pose_map"][1] - row["pose_map"][1]) <= 2.0
                    for direction in ("north", "south"):
                        if row["view"] == direction:
                            counts[f"{direction}_total"] += 1
                            counts[f"{direction}_correct"] += correct
                elif row["expected"] is not None:
                    counts["landmark_total"] += 1
                    counts["landmark_rank1"] += correct
                    counts["landmark_confirmed"] += correct and best["score"] >= cutoff
                    counts["wrong_landmark_confirmed"] += not correct and best["score"] >= cutoff
                else:
                    counts["absent_total"] += 1
                    counts["absent_rejected"] += best["score"] < cutoff
            response[view][method] = {**counts, "threshold": cutoff}
    return response


def choose_blend(queries, bank, old_count, material, center, weight, seed):
    trials = []
    for blend in (0.25, 0.50, 0.75, 1.0):
        scores = run_queries(queries, bank, old_count, material, center, weight, blend, seed)
        calibration = metrics(scores, cutoffs(scores))["image"]["new_weights"]
        quality = (calibration["row_correct"] / calibration["row_total"]
                   + calibration["landmark_confirmed"] / calibration["landmark_total"]
                   + calibration["absent_rejected"] / calibration["absent_total"]) / 3
        trials.append({"blend": blend, "quality": quality, "independent_calibration": calibration})
    best = max(trials, key=lambda item: (item["quality"], -item["blend"]))
    return best["blend"], trials


def public_ref(record):
    return {
        "frame": record["source_frame"], "archive": record["archive"],
        "label": record["label"], "pose_map_xy_yaw": record["pose"].tolist(),
        "category": record["category"], "origin": record["origin"], "key": record["key"],
        "episode": record.get("episode"), "review": record.get("review"),
        "embedding_frame": record["embedding_frame"], "embedding_archive": record["embedding_archive"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=SPEC)
    args = parser.parse_args()
    out = args.out
    spec = read_json(args.config)
    old, metadata, estimate, truth = read_reference(spec)
    added, negatives, queries = read_current(out, metadata, estimate, truth)
    if not added or not negatives:
        raise ValueError("增量训练需要新地点观测和无目标观测")
    calibration_labels = Counter(case["label"] for case in queries["calibration"])
    expected_labels = {case["label"] for case in old} | {None}
    if set(calibration_labels) != expected_labels:
        raise ValueError(f"近重复过滤后校准缺少候选类别 {expected_labels - set(calibration_labels)}")
    bank = [*old, *added]
    center, weight, training = train_projection(bank, negatives, spec["seed"])
    material = materialize_refs(bank, center, weight)
    blend, model_selection = choose_blend(queries["calibration"], bank, len(old), material, center, weight, spec["seed"])
    calibration = run_queries(queries["calibration"], bank, len(old), material, center, weight, blend, spec["seed"])
    limits = cutoffs(calibration)
    np.savez_compressed(
        out / "place_projection_v1.npz", center=center.numpy(), weight=weight.numpy(), blend=blend,
        encoder_sha256=metadata["checkpoint_sha256"], seed=spec["seed"],
    )
    with (out / "augmented_memory_index.jsonl").open("x", encoding="utf-8") as handle:
        for reference in bank:
            handle.write(json.dumps(public_ref(reference), ensure_ascii=False) + "\n")
    test = run_queries(queries["test"], bank, len(old), material, center, weight, blend, spec["seed"])
    regression = run_queries(read_regression(spec, metadata, estimate, truth), bank, len(old), material,
                             center, weight, blend, spec["seed"])
    result = {
        "scene_id": spec["scene_id"], "dataset": read_json(out / "dataset_summary.json"),
        "comparison_reference_frames": {"old": len(old), "added": len(added), "total": len(bank)},
        "added_by_category": dict(Counter(item["category"] for item in added)),
        "added_by_label": dict(Counter(item["label"] for item in added)),
        "weights": training, "blend": blend, "selection": model_selection,
        "calibration_frames_by_label": {
            ("no_indexed_landmark" if label is None else label): count for label, count in calibration_labels.items()
        },
        "pose_error_test": {"absolute_xy_yaw": list(NOISE), "source": "fixed signs per episode from seed"},
        "test": metrics(test, limits), "old_regression": metrics(regression, limits),
        "test_predictions": test, "regression_predictions": regression,
    }
    write_json(out / "incremental_results.json", result)
    print(json.dumps({key: result[key] for key in ("comparison_reference_frames", "added_by_category", "weights",
                                                  "blend", "test", "old_regression")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
