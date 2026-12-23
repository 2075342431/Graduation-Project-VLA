"""OmniVLA 原版与冻结 LoRA 的配对离线评估及本地闭环推理。"""
import base64
import hashlib
import io
import json
import socket
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from decode import decode
from v4_train import _check_leakage, _load_split, _setup_model, r

work = Path(sys.argv[1]).resolve()
checkpoint = Path("v4_real/result_ab_holdout/best.pt")
weights = r.torch.load(checkpoint, map_location="cpu", weights_only=True)
_, mods, _, model, vla, head, projector, device, patches, tokenizer, processor = _setup_model(weights["rank"])
for module in (mods, vla, head, projector):
    module.eval()
base = {key: value.detach().clone() for key, value in mods.state_dict().items()}
states = {"base": base, "lora": weights["mods"]}
active = None


@r.torch.inference_mode()
def predict(group, current, target, instruction):
    global active
    if group != active:
        mods.load_state_dict(states[group], strict=True)
        active = group
    # 上游用随机动作生成占位 token，固定随机数使两组输入相同。
    np.random.seed(0)
    batch = model.data_transformer_omnivla(
        current, instruction, target, np.zeros(4, dtype=np.float32),
        r.PurePromptBuilder, tokenizer, processor)
    actions, modality = model.run_forward_pass(
        vla, head, None, projector, batch, tokenizer, device,
        True, False, False, patches, False)
    result = actions.float().cpu().numpy().reshape(8, 4)
    if modality.item() != 6 or not np.isfinite(result).all():
        raise ValueError("invalid image-goal prediction")
    return result


test = _load_split(work / "test")
for split in ("train", "val"):
    _check_leakage(_load_split(Path("v4_real/dataset_v4_ab_holdout/samples") / split), test)
goal = Image.open(work / "goal.jpg").convert("RGB")
report = dict(epoch=weights["epoch"], sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
for group in states:
    results = []
    for sample in test:
        row = {"time": sample["metadata"]["observation_time"]}
        for key, target in (("short", sample["target"]), ("fixed", goal)):
            prediction = predict(group, sample["current"], target, sample["instruction"])
            delta = (prediction - sample["actions"])[:, :2] * 0.1
            distance = np.linalg.norm(delta, axis=1)
            row[key] = dict(ade=float(distance.mean()), fde=float(distance[-1]),
                            prediction=prediction.tolist(), command=decode(prediction))
        results.append(row)
    report[group] = results
(work / "offline.json").write_text(json.dumps(report, allow_nan=False))

if "--diagnose" in sys.argv:
    validation = _load_split(Path("v4_real/dataset_v4_ab_holdout/samples/val"))
    diagnostic = {}
    for group in states:
        errors = []
        for item in validation:
            output = predict(group, item["current"], item["target"], item["instruction"])
            errors.append(float(np.abs(output - item["actions"]).mean()))
        pairs = []
        for item in test:
            flipped = predict(group, ImageOps.mirror(item["current"]), ImageOps.mirror(goal),
                              item["instruction"])
            pairs.append(decode(flipped)["w"])
        diagnostic[group] = dict(val_l1=float(np.mean(errors)), mirrored_w=pairs)
    (work / "diagnostic.json").write_text(json.dumps(diagnostic))
    sys.exit(0)

with socket.socket(socket.AF_UNIX) as server:
    server.bind(str(work / "infer.sock"))
    server.listen(1)
    server.settimeout(900)
    print("ready", flush=True)
    while True:
        conn, _ = server.accept()
        with conn:
            conn.settimeout(10)
            request = json.loads(conn.makefile("rb").readline())
            if request.get("shutdown"):
                break
            current = Image.open(io.BytesIO(base64.b64decode(request["jpeg"]))).convert("RGB")
            prediction = predict(request["group"], current, goal, request["instruction"])
            response = dict(points=prediction.tolist(), **decode(prediction))
            conn.sendall(json.dumps(response, allow_nan=False).encode() + b"\n")
