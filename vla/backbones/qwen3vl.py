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
    """Loads Qwen3-VL once; encodes one image + raw instruction.

    pooling="last_token": one 2048-d vector (historical baseline).
    pooling="spatial": pooled 2-D image grid tokens plus the final text token,
    shape [pool_grid**2 + 1, 2048]; keeps left/right structure instead of
    collapsing the image into one semantic vector.
    """

    def __init__(self, model_path=DEFAULT_MODEL, max_edge=448, pooling="last_token",
                 device="cuda:0", revision=None, attn="sdpa", pool_grid=8):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if pooling not in ("last_token", "spatial"):
            raise ValueError(f"unsupported pooling: {pooling}")
        self.model_path = str(model_path)
        self.max_edge = int(max_edge)
        self.pooling = pooling
        self.pool_grid = int(pool_grid)
        self.device = torch.device(device)
        self.revision = revision

        kwargs = {"revision": revision} if revision else {}
        self.processor = AutoProcessor.from_pretrained(self.model_path, **kwargs)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path, dtype=torch.bfloat16, attn_implementation=attn, **kwargs,
        ).to(self.device).eval().requires_grad_(False)
        self.feature_dim = int(self._infer_dim())
        self.num_tokens = 1 if pooling == "last_token" else self.pool_grid ** 2 + 1
        self.last_tokens = 0

    def _infer_dim(self):
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        return int(getattr(text_cfg, "hidden_size", 2048))

    @torch.inference_mode()
    def encode(self, image, instruction):
        hidden, inputs = self._forward(image, instruction)
        if self.pooling == "last_token":
            return hidden[:, -1, :].float().cpu()[0]
        return self._spatial_tokens(hidden, inputs)

    @torch.inference_mode()
    def encode_spatial_pair(self, image, instruction):
        """Return raw and deployed pooled image grids from a single forward."""
        hidden, inputs = self._forward(image, instruction)
        grid = self._image_grid(hidden, inputs)
        return (grid[0].permute(1, 2, 0).float().cpu(),
                self._pool_image_grid(grid).float().cpu())

    def _forward(self, image, instruction):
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
        return out.last_hidden_state, inputs

    def _image_grid(self, hidden, inputs):
        grid = inputs["image_grid_thw"][0].tolist()
        merge = int(self.model.config.vision_config.spatial_merge_size)
        gh, gw = grid[1] // merge, grid[2] // merge
        ids = inputs["input_ids"][0]
        pos = (ids == int(self.model.config.image_token_id)).nonzero().flatten()
        if pos.numel() != gh * gw:
            raise RuntimeError(f"image tokens {pos.numel()} != grid {gh}x{gw}")
        return hidden[0, pos, :].view(gh, gw, -1).permute(2, 0, 1).unsqueeze(0)

    def _pool_image_grid(self, grid):
        import torch.nn.functional as F

        pooled = F.adaptive_avg_pool2d(grid, (self.pool_grid, self.pool_grid))
        return pooled[0].permute(1, 2, 0)

    def _spatial_tokens(self, hidden, inputs):
        """Pool the image-token grid to pool_grid^2 cells; append the text token."""
        pooled = self._pool_image_grid(self._image_grid(hidden, inputs)).reshape(self.pool_grid ** 2, -1)
        last = hidden[0, -1, :].unsqueeze(0)
        return torch.cat([pooled, last], 0).float().cpu()

    def encode_batch(self, images, instruction):
        """Convenience for offline extraction; one forward per image."""
        return torch.stack([self.encode(img, instruction) for img in images], 0)
