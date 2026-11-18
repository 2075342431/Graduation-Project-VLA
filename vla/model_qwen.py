"""Lightweight action head on top of frozen Qwen3-VL features."""

from __future__ import annotations

import torch
import torch.nn as nn


class QwenVLAHead(nn.Module):
    def __init__(self, feature_dim=2048, num_waypoints=10, dropout=0.1, use_goal=False):
        super().__init__()
        self.num_waypoints = int(num_waypoints)
        self.use_goal = bool(use_goal)
        self.norm = nn.LayerNorm(int(feature_dim))
        in_dim = int(feature_dim) + 1 + (3 if self.use_goal else 0)
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
        )
        self.wp_head = nn.Linear(256, self.num_waypoints * 2)
        self.stop_head = nn.Linear(256, 1)
        self.cmd_head = nn.Linear(256, 2)

    def forward(self, feature, goal, speed):
        parts = [self.norm(feature)]
        if self.use_goal:
            parts.append(goal)
        parts.append(speed)
        h = self.fusion(torch.cat(parts, dim=-1))
        wp = self.wp_head(h).view(-1, self.num_waypoints, 2)
        return wp, self.stop_head(h).squeeze(-1), self.cmd_head(h)
