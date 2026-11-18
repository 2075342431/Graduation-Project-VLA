"""Frozen Qwen3-VL-2B image-language feature extractor for the VLA baseline."""

from __future__ import annotations

import io
from pathlib import Path

import torch
from PIL import Image, ImageOps

DEFAULT_MODEL = "/workspace/coworld_assets/hf/Qwen3-VL-2B-Instruct"


def load_image(source, max_edge=448):
    """Load a path/bytes/PIL image as RGB and limit its longest edge."""
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    elif isinstance(source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(source)).convert("RGB")
    else:
        with Image.open(Path(source)) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
    image.thumbnail((int(max_edge), int(max_edge)), Image.Resampling.LANCZOS)
    return image


class Qwen3VLBackbone:
    """Loads Qwen3-VL once; encodes one image + raw instruction into a vector.

    The model is frozen and runs in BF16 on one GPU. `encode` returns a
    float32 CPU tensor so feature caching and ROS inference share the same
    representation.
    """

    def __init__(self, model_path=DEFAULT_MODEL, max_edge=448, pooling="last_token",
                 device="cuda:0", revision=None, attn="sdpa"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if pooling != "last_token":
            raise ValueError(f"unsupported pooling: {pooling}")
        self.model_path = str(model_path)
        self.max_edge = int(max_edge)
        self.pooling = pooling
        self.device = torch.device(device)
        self.revision = revision

        kwargs = {"revision": revision} if revision else {}
        self.processor = AutoProcessor.from_pretrained(self.model_path, **kwargs)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path, dtype=torch.bfloat16, attn_implementation=attn, **kwargs,
        ).to(self.device).eval().requires_grad_(False)
        self.feature_dim = int(self._infer_dim())
        self.last_tokens = 0

    def _infer_dim(self):
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        return int(getattr(text_cfg, "hidden_size", 2048))

    @torch.inference_mode()
    def encode(self, image, instruction):
        image = load_image(image, self.max_edge)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction or ""},
            ],
        }]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device)
        self.last_tokens = int(inputs["input_ids"].shape[1])
        out = self.model.model(**inputs, use_cache=False, return_dict=True)
        return out.last_hidden_state[:, -1, :].float().cpu()[0]

    def encode_batch(self, images, instruction):
        """Convenience for offline extraction; one forward per image."""
        return torch.stack([self.encode(img, instruction) for img in images], 0)
