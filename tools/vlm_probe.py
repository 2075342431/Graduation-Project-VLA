#!/usr/bin/env python3
"""单图 VLM 加载/特征探针。独立运行，不连接 ROS 或控制车辆。"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct",
                   help="Hugging Face 模型 ID，或已有的本地权重目录")
    p.add_argument("--revision", default=None, help="可选：固定模型 commit/revision")
    p.add_argument("--image", type=Path, required=True, help="一张本地 RGB 图像")
    p.add_argument("--instruction", default="沿当前通道向前行驶，到地头停下。")
    p.add_argument("--mode", choices=["features", "generate"], default="features")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-edge", type=int, default=640,
                   help="预处理前保持宽高比，限制最长边像素")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--out", type=Path, help="可选：保存测量 JSON")
    p.add_argument("--feature-out", type=Path,
                   help="features 模式下，可选保存最后一次的特征张量及元数据")
    args = p.parse_args()
    if not args.image.is_file():
        p.error("--image 必须指向已有图像")
    if args.max_edge < 32 or args.repeat < 1 or args.warmup < 0:
        p.error("max-edge 至少为 32，repeat 至少为 1，warmup 不得为负")
    if args.mode != "features" and args.feature_out:
        p.error("--feature-out 只用于 features 模式")
    return args


def percentile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def main():
    args = parse_args()
    # 延迟导入，--help 在没有模型环境的机器上也可使用。
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("该探针要求 CUDA GPU；请在 5090 主机的独立 VLM 环境运行。")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("当前 GPU / PyTorch 环境不支持本探针使用的 BF16。")

    # 先验证图像，避免加载权重后才发现输入不可读。
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    original_size = list(image.size)
    image.thumbnail((args.max_edge, args.max_edge), Image.Resampling.LANCZOS)
    free_before, total = torch.cuda.mem_get_info(device)
    gib = 1024 ** 3
    print(f"GPU: {torch.cuda.get_device_name(device)}; "
          f"free={free_before / gib:.2f}/{total / gib:.2f} GiB", flush=True)
    print(f"loading {args.model} (BF16, SDPA, no CPU offload)", flush=True)

    kwargs = {"revision": args.revision} if args.revision else {}
    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, **kwargs)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16,
        device_map={"": str(device)}, attn_implementation="sdpa", **kwargs,
    ).eval().requires_grad_(False)
    torch.cuda.synchronize(device)
    load_s = time.perf_counter() - t_load
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": args.instruction},
    ]}]

    def one_step():
        # 单图 batch=1；耗时包含 processor、传输、前向和结果拷回 CPU，
        # 不包含磁盘读图、ROS 通信、安全控制器或 Isaac 渲染。
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            if args.mode == "features":
                # 直接取多模态主干输出，不逐 token 生成文本，也不计算词表 logits。
                outputs = model.model(**inputs, use_cache=False, return_dict=True)
                # 只是一种待验证的 pooling 基线，不代表已训练好的导航表示。
                feature = outputs.last_hidden_state[:, -1, :].float().cpu()
                result = {"feature_shape": list(feature.shape)}
            else:
                ids = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                )
                new_ids = ids[:, inputs["input_ids"].shape[1]:]
                result = {
                    "text": processor.batch_decode(new_ids, skip_special_tokens=True)[0],
                    "generated_tokens": int(new_ids.shape[1]),
                }
                feature = None
        return result, feature, int(inputs["input_ids"].shape[1])

    for _ in range(args.warmup):
        one_step()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    feature = None
    for _ in range(args.repeat):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        result, feature, input_tokens = one_step()
        torch.cuda.synchronize(device)
        times.append(1000 * (time.perf_counter() - start))

    free_after, _ = torch.cuda.mem_get_info(device)
    report = {
        "model": args.model,
        "requested_revision": args.revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "mode": args.mode,
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": importlib.metadata.version("transformers"),
        "dtype": "bfloat16", "attention": "sdpa",
        "image": str(args.image.resolve()),
        "original_image_wh": original_size,
        "resized_image_wh": list(image.size),
        "instruction": args.instruction,
        "feature_pooling": "last_prompt_token" if args.mode == "features" else None,
        "input_tokens": input_tokens,
        "load_seconds": round(load_s, 3),
        "warmup": args.warmup, "repeat": args.repeat,
        "preprocess_and_inference_ms": {
            "median": round(statistics.median(times), 3),
            "p95": round(percentile(times, 0.95), 3),
            "samples": [round(t, 3) for t in times],
        },
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / gib, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / gib, 3),
        "free_before_gib": round(free_before / gib, 3),
        "free_after_gib": round(free_after / gib, 3),
        "result": result,
    }
    if args.feature_out:
        args.feature_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"feature": feature, "metadata": report}, args.feature_out)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
