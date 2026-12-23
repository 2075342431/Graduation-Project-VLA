"""Compare native and deployed Qwen grids with the same probe capacity."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from diagnose_field_vision import metrics
from vla.backbones.qwen3vl import Qwen3VLBackbone
from vla.data.episode_dataset import EpisodeDataset, _decode_jpeg, filter_success, list_episodes


class GridProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(2048, 64)
        self.position = nn.Linear(6, 64)
        self.queries = nn.Parameter(torch.randn(4, 64) / 8)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.result = nn.Sequential(nn.Flatten(1), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, grid):
        _, h, w, _ = grid.shape
        y, x = torch.meshgrid((torch.arange(h, device=grid.device) + 0.5) / h,
                              (torch.arange(w, device=grid.device) + 0.5) / w, indexing="ij")
        xy = torch.stack((x, y), dim=-1)
        position = torch.cat((xy, torch.sin(torch.pi * xy), torch.cos(torch.pi * xy)), dim=-1)
        tokens = (self.project(grid) + self.position(position)).flatten(1, 2)
        queries = self.queries[None].expand(len(grid), -1, -1)
        decoded, _ = self.attention(queries, tokens, tokens, need_weights=False)
        return self.result(decoded)


INSTRUCTION = "Follow the current furrow straight ahead and stop at the headland."


def training_examples(per_bin):
    episodes = filter_success(list_episodes("data/episodes/field_v2/field_s000_offset"))
    dataset = EpisodeDataset(episodes, {}, train=False, augment=False)
    random = np.random.default_rng(42)
    bins = {}
    for i, sample in enumerate(dataset.samples):
        _, frame, *_, cte, heading = sample
        if frame % 3 or not np.isfinite([cte, heading]).all():
            continue
        key = tuple(np.where(np.abs([cte, heading]) > 0.035, np.sign([cte, heading]), 0))
        bins.setdefault(key, []).append(i)
    for key, indices in sorted(bins.items()):
        for index in sorted(random.choice(indices, min(per_bin, len(indices)), replace=False)):
            ep, frame, *_, cte, heading = dataset.samples[index]
            path = dataset.episodes[ep]["path"]
            rgb = _decode_jpeg(dataset._read_jpeg(path, frame))
            yield Image.fromarray(rgb), (float(cte), float(heading)), [path, frame]


def test_examples(path):
    for gt in sorted(path.glob("*/ground_truth.json")):
        labels = json.loads(gt.read_text())
        yield (gt.with_name("rgb.png"), (labels["cte_m"], labels["heading_error_rad"]),
               str(gt.parent))


def encode(examples, backbone):
    raw, pooled, labels, ids = [], [], [], []
    for image, target, name in examples:
        a, b = backbone.encode_spatial_pair(image, INSTRUCTION)
        raw.append(a.half())
        pooled.append(b.half())
        labels.append(target)
        ids.append(name)
    print(f"encoded {len(ids)} samples", flush=True)
    return [torch.stack(raw), torch.stack(pooled)], torch.tensor(labels), ids


def score(prediction, target):
    result = {}
    for selection, mask in (("all", np.ones(len(target), dtype=bool)),
                            ("joint", (np.abs(target) > 0.04).all(axis=1))):
        if mask.any():
            result[selection] = {label: metrics(prediction[mask, i], target[mask, i], 0.02)
                                 for i, label in enumerate(("cte", "heading"))}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--per-bin", type=int, default=24)
    args = parser.parse_args()
    backbone = Qwen3VLBackbone(pooling="spatial")
    train, labels, manifest = encode(training_examples(args.per_bin), backbone)
    tests = {path.name: encode(test_examples(path), backbone) for path in args.test}
    del backbone
    results = {key: {"zero": score(np.zeros_like(y.numpy()), y.numpy())}
               for key, (_, y, _) in tests.items()}
    parameter_count = sum(p.numel() for p in GridProbe().parameters())
    for seed in range(3):
        for i, name in enumerate(("raw_8x14", "pooled_8x8")):
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = GridProbe().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(args.epochs):
                for batch in torch.randperm(len(labels), generator=generator).split(24):
                    prediction = model(train[i][batch].cuda().float())
                    loss = nn.functional.smooth_l1_loss(prediction / 0.2, labels[batch].cuda() / 0.2)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.inference_mode():
                for key, (features, y, _) in tests.items():
                    prediction = model(features[i].cuda().float()).cpu().numpy()
                    results[key].setdefault(name, {})[str(seed)] = score(prediction, y.numpy())
            print(f"{seed} {name} finished", flush=True)
    report = {"checkpoint_backbone": "Qwen3-VL-2B-Instruct", "instruction": INSTRUCTION,
              "epochs": args.epochs, "per_bin": args.per_bin, "raw_grid": list(train[0].shape[1:]),
              "pooled_grid": list(train[1].shape[1:]), "params_per_probe": parameter_count,
              "train_manifest": manifest, "test_manifest": {k: x[2] for k, x in tests.items()},
              "results": results}
    with args.out.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
