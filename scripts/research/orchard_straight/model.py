"""Three supervised trajectory modes for forward travel and lane recovery."""
import math

import numpy as np
import torch
from torch import nn

from vla.data.lidar_features import scan_geometry

DT = .5
HORIZON = 10
SPEEDS = (.24, .32, .40)
RECOVERY = (.59, .73, .89)
EPS = 1e-4


def visual_summary(feature):
    # Retain pooled left/right spatial contrast alongside the prompt token.
    feature = np.asarray(feature, dtype=np.float32)
    grid = feature[:-1].reshape(8, 8, -1)
    return np.concatenate((feature[-1], grid[:, :4].mean((0, 1)) - grid[:, 4:].mean((0, 1))))


def scan_input(ranges, start, step):
    ranges = np.asarray(ranges, dtype=np.float32)
    angle = start + np.arange(len(ranges)) * step
    valid = np.isfinite(ranges) & (ranges > .15) & (ranges < 9)
    x = ranges[valid] * np.cos(angle[valid])
    y = ranges[valid] * np.sin(angle[valid])
    rows = []
    for sign in (1, -1):
        mask = (x > -2.8) & (x < 5.0) & (sign*y > .9) & (sign*y < 3.6)
        xx, yy = x[mask], y[mask]
        if len(xx) >= 8 and np.ptp(xx) >= 1.8:
            # Robust enough for mixed trunks/support posts. Keep reliability as an input.
            fit = np.polyfit(xx, yy, 1)
            error = np.abs(yy - np.polyval(fit, xx))
            keep = error <= max(.17, 2.0*float(np.median(error)))
            if keep.sum() >= 6 and np.ptp(xx[keep]) >= 1.5:
                fit = np.polyfit(xx[keep], yy[keep], 1)
            rows.extend((np.clip(fit[1], -4., 4.), np.clip(fit[0], -.55, .55), float(keep.mean())))
        else:
            rows.extend((0., 0., 0.))
    return np.concatenate((scan_geometry(ranges, start, step), np.asarray(rows, np.float32)))


def paths_from_geometry(geometry, scale=None):
    """Generate body-frame trajectories from lane geometry and recovery mode."""
    e, yaw = geometry[:, 0, None, None], geometry[:, 1, None, None]
    speeds = geometry.new_tensor(SPEEDS)[None, :, None]
    recovery = geometry.new_tensor(RECOVERY)[None, :, None]
    times = DT * torch.arange(1, HORIZON+1, device=geometry.device, dtype=geometry.dtype)
    station = speeds * times
    if scale is not None:
        station = station * scale[:, :, None]
    y = (e + (torch.tan(yaw) + e/recovery)*station)*torch.exp(-station/recovery) - e
    return torch.stack((torch.cos(yaw)*station + torch.sin(yaw)*y,
                        -torch.sin(yaw)*station + torch.cos(yaw)*y), dim=-1)


class CandidateHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scan_mean", torch.zeros(46))
        self.register_buffer("scan_scale", torch.ones(46))
        self.visual = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, 24), nn.Tanh(), nn.Dropout(.1))
        self.geometry = nn.Sequential(nn.Linear(46, 72), nn.SiLU(), nn.Linear(72, 48), nn.SiLU())
        self.geo_out = nn.Linear(48, 2)
        self.fusion = nn.Sequential(nn.Linear(72, 48), nn.SiLU())
        self.scale = nn.Linear(48, 3)
        self.mode = nn.Linear(48, 3)
        self.stop = nn.Linear(48, 1)

    def forward(self, image, scan):
        normalized = ((scan-self.scan_mean)/self.scan_scale).clamp(-8, 8)
        geom = self.geometry(normalized)
        fused = self.fusion(torch.cat((geom, self.visual(image)), dim=-1))
        geometry = .95 * self.geo_out(geom).tanh()
        speed_scale = .78 + .30 * self.scale(fused).sigmoid()
        return paths_from_geometry(geometry, speed_scale), self.mode(fused), self.stop(fused).flatten(), geometry


def select_path(paths, logits, ranges, start, step, clearance=.42):
    """Rank generated paths using learned scores and a lidar clearance veto."""
    ranges = np.asarray(ranges)
    angle = start+np.arange(len(ranges))*step
    valid = np.isfinite(ranges) & (ranges > .05) & (ranges < 5.)
    if not valid.any():
        return None, [None]*len(paths)
    xy = ranges[valid, None] * np.stack([np.cos(angle[valid]), np.sin(angle[valid])], axis=-1)
    margins = []
    for wp in paths:
        points = np.vstack(([0., 0.], wp))
        seg = np.diff(points, axis=0)
        delta = xy[:, None, :] - points[:-1][None, :, :]
        projection = ((delta*seg).sum(-1) / np.maximum((seg*seg).sum(-1), EPS)).clip(0., 1.)
        min_range = float(np.linalg.norm(delta-projection[..., None]*seg, axis=-1).min())
        margins.append(min_range if (np.diff(points[:, 0]) > 0).all() else 0.)
    feasible = [i for i, gap in enumerate(margins) if gap >= clearance]
    return (max(feasible, key=lambda i:float(logits[i])) if feasible else None), margins


def label(x, y, yaw, v, center, end):
    cte = y-center
    severity = abs(cte) + .80*abs(math.remainder(yaw, math.tau))
    mode = 0 if severity > .28 else 1 if severity > .13 else 2
    brake = x >= end - min(.30, .16+max(v, 0.)*.30) and abs(cte) <= .27
    return (cte, math.remainder(yaw, math.tau)), mode, bool(brake)
