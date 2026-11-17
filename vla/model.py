"""Small image-language-waypoint policy used for the first closed-loop VLA."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class VLAWaypointNet(nn.Module):
    def __init__(self, text_embeds, num_waypoints=10, pretrained=True, dropout=0.1,
                 use_goal=True):
        super().__init__()
        self.num_waypoints = int(num_waypoints)
        # 主方法默认不接收目标坐标：目标必须由图像 + 语言推断。
        # use_goal=True 仅保留给旧 checkpoint 和 oracle-goal 上界消融。
        self.use_goal = bool(use_goal)
        self.register_buffer("text_embeds", text_embeds.float(), persistent=True)

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.vision = resnet18(weights=weights)
        self.vision.fc = nn.Identity()

        self.text_proj = nn.Sequential(
            nn.Linear(text_embeds.shape[1], 256),
            nn.ReLU(inplace=True),
        )
        in_dim = 512 + 256 + 1 + (3 if self.use_goal else 0)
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

    def forward(self, image, text_idx, goal, speed):
        img = self.vision(image)
        txt = self.text_proj(self.text_embeds[text_idx])
        parts = [img, txt]
        if self.use_goal:
            parts.append(goal)
        parts.append(speed)
        h = self.fusion(torch.cat(parts, dim=-1))
        wp = self.wp_head(h).view(-1, self.num_waypoints, 2)
        return wp, self.stop_head(h).squeeze(-1), self.cmd_head(h)
