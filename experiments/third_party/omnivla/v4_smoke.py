"""V4 OmniVLA training-contract smoke test.

Run inside the remote ``data/omnivla`` working directory with the omnivla
environment. The script loads one exported ``v4.omnivla.sample.v1`` .npz
sample, builds the real OmniVLA batch, performs one forward/backward update on
lightly adapted LoRA weights, and saves a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from load import r, root


def load_sample(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "instruction", "goal_pose", "actions", "camera_validity",
            "camera_names", "current_front_jpeg", "target_front_jpeg",
        }
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"sample is missing keys: {missing}")
        instruction = str(archive["instruction"].item())
        goal_pose = np.asarray(archive["goal_pose"], dtype=np.float32)
        actions = np.asarray(archive["actions"], dtype=np.float32)
        camera_names = tuple(str(name) for name in archive["camera_names"].tolist())
        validity = np.asarray(archive["camera_validity"], dtype=bool)
        if goal_pose.shape != (4,):
            raise ValueError(f"goal_pose shape must be (4,), got {goal_pose.shape}")
        if actions.shape != (8, 4):
            raise ValueError(f"actions shape must be (8, 4), got {actions.shape}")
        if camera_names != ("front", "left", "right", "rear"):
            raise ValueError(f"camera order must be front,left,right,rear; got {camera_names}")
        if validity.shape != (4,) or not bool(validity[0]):
            raise ValueError(
                "the current OmniVLA smoke adapter requires a valid front camera "
                f"and four masks; got validity {validity.tolist()}")
        for index, camera in enumerate(camera_names):
            raw = np.asarray(archive[f"current_{camera}_jpeg"])
            if bool(validity[index]) and raw.size == 0:
                raise ValueError(
                    f"camera {camera} is marked valid but current JPEG is empty")
        current = Image.open(__import__("io").BytesIO(archive["current_front_jpeg"].tobytes())).convert("RGB")
        target = Image.open(__import__("io").BytesIO(archive["target_front_jpeg"].tobytes())).convert("RGB")
    if not np.isfinite(goal_pose).all() or not np.isfinite(actions).all():
        raise ValueError("sample contains non-finite values")
    return instruction, goal_pose, actions, current, target, validity.tolist(), camera_names


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")

    instruction, goal_pose, labels, current, target, validity, camera_names = load_sample(args.sample)
    r.satellite = False
    r.pose_goal = False
    r.image_goal = True
    r.lan_prompt = False

    cfg = r.InferenceConfig()
    cfg.vla_path = str(root / "omnivla-original")
    vla, head, projector, device, patches, tokenizer, processor = r.define_model(cfg)
    for module in (vla, head, projector):
        module.eval().requires_grad_(False)

    try:
        from adapters_v4 import attach
    except ImportError:
        from adapters import attach

    mods = attach(vla, head, rank=args.rank)
    trainable = [parameter for parameter in mods.parameters() if parameter.requires_grad]
    optimizer = r.torch.optim.AdamW(trainable, lr=args.lr)
    blank = Image.new("RGB", (224, 224))
    model = r.Inference(".", "xxxx", None, 0, blank, tokenizer, processor)

    import contextlib
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(r.Inference.run_forward_pass))
    if source.count("torch.no_grad()") != 2:
        raise RuntimeError("unexpected upstream run_forward_pass no_grad layout")
    exec(source.replace("torch.no_grad()", "__import__('contextlib').nullcontext()"), r.__dict__)

    history = []
    for step in range(args.steps):
        batch = model.data_transformer_omnivla(
            current, instruction, target, goal_pose,
            r.PurePromptBuilder, tokenizer, processor,
        )
        batch["actions"] = r.torch.from_numpy(labels.copy()).unsqueeze(0).to(device).to(r.torch.bfloat16)
        predicted, _ = r.run_forward_pass(
            model, vla, head, None, projector, batch, tokenizer, device,
            True, False, False, patches, False, mode="train",
        )
        prediction = predicted[0].float()
        target_tensor = r.torch.from_numpy(labels).to(device).float()
        loss = (prediction - target_tensor).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = r.torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        values = {
            "step": step + 1,
            "loss": float(loss.detach().cpu()),
            "grad_norm": float(grad_norm.detach().cpu()),
            "actions_shape": list(prediction.shape),
            "finite": bool(r.torch.isfinite(prediction).all().item() and r.torch.isfinite(loss).item()),
        }
        history.append(values)
        print(json.dumps(values, ensure_ascii=False), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "v4_smoke.pt"
    r.torch.save(mods.state_dict(), checkpoint)
    report = {
        "status": "ok",
        "schema_version": "v4.omnivla.sample.v1",
        "instruction": instruction,
        "goal_pose_shape": list(goal_pose.shape),
        "actions_shape": list(labels.shape),
        "camera_validity": {
            camera: bool(validity[index])
            for index, camera in enumerate(camera_names)
        },
        "consumed_cameras": {"current": ["front"], "target": ["front"]},
        "carried_but_not_consumed": ["left", "right", "rear"],
        "model": str(cfg.vla_path),
        "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
        "history": history,
        "checkpoint": str(checkpoint),
    }
    (args.output / "smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"V4_SMOKE_OK {checkpoint}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
