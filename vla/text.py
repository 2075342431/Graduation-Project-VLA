"""Frozen MiniLM instruction embeddings shared by training and inference."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


@torch.no_grad()
def embed_instructions(instructions, device="cpu", batch_size=32):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    model = AutoModel.from_pretrained(TEXT_MODEL).to(device).eval()
    out = []
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i:i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(**enc).last_hidden_state
        emb = F.normalize(mean_pool(hidden, enc["attention_mask"]), dim=-1)
        out.append(emb.cpu())
    if not out:
        return torch.zeros((0, 384), dtype=torch.float32)
    return torch.cat(out, 0).float()


def build_text_table(instructions, cache_path=None):
    """Return (instructions, [K,384] tensor), reusing a cache when possible."""
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            data = torch.load(cache_path, map_location="cpu", weights_only=True)
            if data.get("instructions") == list(instructions):
                return list(instructions), data["embeds"]
    embeds = embed_instructions(list(instructions))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"instructions": list(instructions), "embeds": embeds}, cache_path)
    return list(instructions), embeds
