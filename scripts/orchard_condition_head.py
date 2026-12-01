"""Shared small task-conditional head used by orchard pilots."""

import math

import torch
from torch import nn


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(2048, 64)
        self.condition = nn.Linear(2048, 64)
        self.fuse = nn.Sequential(nn.Linear(168, 128), nn.GELU(), nn.Linear(128, 128),
                                  nn.GELU(), nn.Linear(128, 21))

    def forward(self, visual, geometry, condition):
        return self.fuse(torch.cat((self.visual(visual), self.condition(condition), geometry), dim=-1))


def tensors(observations, sides, group):
    visual, language, geometry = [torch.stack(x).to(sides.device) for x in zip(*observations)]
    visual = nn.functional.normalize(visual, dim=-1) * math.sqrt(2048)
    if group == "task_id":
        condition = torch.zeros_like(visual)
        condition[torch.arange(len(sides), device=sides.device), sides] = math.sqrt(2048)
    elif group == "language":
        cond = language[torch.arange(len(sides), device=sides.device), sides]
        condition = nn.functional.normalize(cond, dim=-1) * math.sqrt(2048)
    else:
        condition = torch.zeros_like(visual)
    return visual, geometry, condition
