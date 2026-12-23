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
        self.cte_head = nn.Linear(256, 1)

    def forward(self, feature, goal, speed, return_aux=False):
        parts = [self.norm(feature)]
        if self.use_goal:
            parts.append(goal)
        parts.append(speed)
        h = self.fusion(torch.cat(parts, dim=-1))
        wp = self.wp_head(h).view(-1, self.num_waypoints, 2)
        out = (wp, self.stop_head(h).squeeze(-1), self.cmd_head(h))
        if return_aux:
            # 横向偏差辅助头：只用于训练，推理时仍走 waypoint/cmd。
            return out + (self.cte_head(h).squeeze(-1),)
        return out


class QwenSpatialHead(nn.Module):
    """Action head over spatial image tokens + language token.

    Vision tokens keep their 2-D layout (pool_grid x pool_grid) so the head can
    decode left/right offsets; the final text token carries the instruction.
    """

    def __init__(self, feature_dim=2048, num_waypoints=10, num_tokens=65,
                 pool_grid=8, embed=256, depth=2, nhead=4, dropout=0.1,
                 use_goal=False):
        super().__init__()
        self.num_waypoints = int(num_waypoints)
        self.use_goal = bool(use_goal)
        self.num_tokens = int(num_tokens)
        self.pool_grid = int(pool_grid)
        self.proj = nn.Linear(int(feature_dim), embed)
        self.pos = nn.Parameter(torch.zeros(self.num_tokens, embed))
        self.cls = nn.Parameter(torch.zeros(1, embed))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            embed, nhead, 4 * embed, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(embed)
        in_dim = embed + 1 + (3 if self.use_goal else 0)
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, embed),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed, embed),
            nn.ReLU(inplace=True),
        )
        self.wp_head = nn.Linear(embed, self.num_waypoints * 2)
        self.stop_head = nn.Linear(embed, 1)
        self.cmd_head = nn.Linear(embed, 2)
        self.cte_head = nn.Linear(embed, 1)
        self.heading_head = nn.Linear(embed, 1)

    def forward(self, feature, goal, speed, return_aux=False):
        if feature.dim() == 2:
            feature = feature.unsqueeze(1)
        x = self.proj(feature) + self.pos
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = self.encoder(torch.cat([cls, x], dim=1))
        h = self.norm(x[:, 0])
        parts = [h]
        if self.use_goal:
            parts.append(goal)
        parts.append(speed)
        h = self.fusion(torch.cat(parts, dim=-1))
        wp = self.wp_head(h).view(-1, self.num_waypoints, 2)
        out = (wp, self.stop_head(h).squeeze(-1), self.cmd_head(h))
        if return_aux:
            return out + (self.cte_head(h).squeeze(-1),
                          self.heading_head(h).squeeze(-1))
        return out


class QwenFusionHead(QwenSpatialHead):
    """Spatial vision tokens + ego-frame lidar range bins.

    The critique's ladder is spatial preservation > geometry fusion > temporal
    memory: vision keeps its 2-D tokens, lidar only enters as a side branch.
    """

    def __init__(self, feature_dim=2048, num_waypoints=10, num_tokens=65,
                 pool_grid=8, embed=256, depth=2, nhead=4, dropout=0.1,
                 use_goal=False, lidar_dim=32, lidar_embed=64):
        super().__init__(feature_dim=feature_dim, num_waypoints=num_waypoints,
                         num_tokens=num_tokens, pool_grid=pool_grid,
                         embed=embed, depth=depth, nhead=nhead,
                         dropout=dropout, use_goal=use_goal)
        self.lidar_dim = int(lidar_dim)
        self.lidar_mlp = nn.Sequential(
            nn.Linear(self.lidar_dim, lidar_embed),
            nn.ReLU(inplace=True),
            nn.Linear(lidar_embed, lidar_embed),
            nn.ReLU(inplace=True),
        )
        in_dim = embed + int(lidar_embed) + 1 + (3 if self.use_goal else 0)
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, embed),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed, embed),
            nn.ReLU(inplace=True),
        )

    def forward(self, feature, goal, speed, lidar=None, return_aux=False):
        if feature.dim() == 2:
            feature = feature.unsqueeze(1)
        x = self.proj(feature) + self.pos
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = self.encoder(torch.cat([cls, x], dim=1))
        h = self.norm(x[:, 0])
        if lidar is None:
            raise ValueError("QwenFusionHead requires lidar input")
        parts = [h, self.lidar_mlp(lidar)]
        if self.use_goal:
            parts.append(goal)
        parts.append(speed)
        h = self.fusion(torch.cat(parts, dim=-1))
        wp = self.wp_head(h).view(-1, self.num_waypoints, 2)
        out = (wp, self.stop_head(h).squeeze(-1), self.cmd_head(h))
        if return_aux:
            return out + (self.cte_head(h).squeeze(-1),
                          self.heading_head(h).squeeze(-1))
        return out


class QwenGeomFusionHead(QwenSpatialHead):
    """Lidar tower regresses (cte, heading); those two states feed the head.

    A plain concat lets the vision CLS shortcut (row progress) starve the lidar
    branch; supervising the 2-D geometry state directly forces it to carry the
    lateral signal that waypoints need.
    """

    def __init__(self, feature_dim=2048, num_waypoints=10, num_tokens=65,
                 pool_grid=8, embed=256, depth=2, nhead=4, dropout=0.1,
                 use_goal=False, lidar_dim=39, lidar_embed=64):
        super().__init__(feature_dim=feature_dim, num_waypoints=num_waypoints,
                         num_tokens=num_tokens, pool_grid=pool_grid,
                         embed=embed, depth=depth, nhead=nhead,
                         dropout=dropout, use_goal=use_goal)
        self.lidar_dim = int(lidar_dim)
        self.lidar_mlp = nn.Sequential(
            nn.Linear(self.lidar_dim, lidar_embed),
            nn.ReLU(inplace=True),
            nn.Linear(lidar_embed, lidar_embed),
            nn.ReLU(inplace=True),
        )
        self.geom_head = nn.Linear(lidar_embed, 2)
        # Zero-init residual so the geometry tower can drive lateral waypoints
        # directly; gradients through the shared MLP alone were too weak.
        self.wp_geom = nn.Linear(2, self.num_waypoints * 2)
        nn.init.zeros_(self.wp_geom.weight)
        nn.init.zeros_(self.wp_geom.bias)
        in_dim = embed + 2 + 1 + (3 if self.use_goal else 0)
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, embed),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed, embed),
            nn.ReLU(inplace=True),
        )

    def forward(self, feature, goal, speed, lidar=None, return_aux=False):
        if feature.dim() == 2:
            feature = feature.unsqueeze(1)
        x = self.proj(feature) + self.pos
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = self.encoder(torch.cat([cls, x], dim=1))
        h = self.norm(x[:, 0])
        if lidar is None:
            raise ValueError("QwenGeomFusionHead requires lidar input")
        geom = self.geom_head(self.lidar_mlp(lidar))
        parts = [h, geom]
        if self.use_goal:
            parts.append(goal)
        parts.append(speed)
        h = self.fusion(torch.cat(parts, dim=-1))
        wg = self.wp_geom(geom).view(-1, self.num_waypoints, 2)
        wp = self.wp_head(h).view(-1, self.num_waypoints, 2) + wg
        out = (wp, self.stop_head(h).squeeze(-1), self.cmd_head(h))
        if return_aux:
            return out + (geom[:, 0], geom[:, 1], wg)
        return out
