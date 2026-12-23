"""Ego-frame LiDAR range bins: compact geometry input for the fusion head."""

from __future__ import annotations

import numpy as np

NUM_BINS = 32
LIDAR_DIM = NUM_BINS + 7
MAX_RANGE = 8.0


def scan_bins(ranges, angle_min, angle_increment, num_bins=NUM_BINS,
              max_range=MAX_RANGE):
    """Min range per equal angle bin, normalized to [0, 1]; inf -> 1.0."""
    r = np.asarray(ranges, dtype=np.float32).reshape(-1)
    out = np.full(num_bins, max_range, dtype=np.float32)
    if r.size:
        ang = angle_min + np.arange(r.size, dtype=np.float32) * angle_increment
        ok = np.isfinite(r) & (r > 0.05)
        if ok.any():
            idx = np.floor((ang[ok] + np.pi) / (2.0 * np.pi) * num_bins)
            idx = idx.astype(np.int64) % num_bins
            np.minimum.at(out, idx, np.minimum(r[ok], max_range))
    return (out / max_range).astype(np.float32)


def episode_scan_bins(scan, num_bins=NUM_BINS, max_range=MAX_RANGE):
    """Collector stores 360 beams uniformly over [-pi, pi)."""
    n = len(scan)
    if n == 0:
        return np.ones(num_bins, dtype=np.float32)
    inc = 2.0 * np.pi / n
    return scan_bins(scan, -np.pi, inc, num_bins=num_bins, max_range=max_range)


def _fit_ridge(x, y):
    """Robust y = a*x + b. Returns (a, b, inlier_frac) or None."""
    if x.size < 15:
        return None
    a, b = np.polyfit(x, y, 1)
    keep = np.ones(x.size, dtype=bool)
    for _ in range(2):
        res = np.abs(y - (a * x + b))
        keep = res < max(0.08, 3.0 * float(np.median(res)))
        if int(keep.sum()) < 12:
            return None
        a, b = np.polyfit(x[keep], y[keep], 1)
    frac = float(keep.sum()) / float(x.size)
    return float(a), float(b), frac


def scan_geometry(ranges, angle_min, angle_increment, num_bins=NUM_BINS,
                  max_range=MAX_RANGE):
    """Range bins plus both furrow ridges fitted as lines in the ego frame.

    Plant returns are sparse, so per-bin minima alone are noisy; the line
    intercept/slope is what actually encodes lateral offset and heading.
    """
    r = np.asarray(ranges, dtype=np.float32).reshape(-1)
    feats = np.zeros(7, dtype=np.float32)
    if r.size >= 30:
        ang = angle_min + np.arange(r.size, dtype=np.float32) * angle_increment
        m = np.isfinite(r) & (r > 0.15) & (r < 10.0)
        x = r[m] * np.cos(ang[m])
        y = r[m] * np.sin(ang[m])
        for side, slot in ((1.0, 0), (-1.0, 2)):
            k = ((y * side) > 0.25) & ((y * side) < 2.0) & (x > -1.0) & (x < 8.0)
            fit = _fit_ridge(x[k], y[k])
            if fit is not None:
                a, b, frac = fit
                feats[slot] = np.clip(b / 3.0, -1.0, 1.0)
                feats[slot + 1] = np.clip(a, -0.5, 0.5)
                feats[4 + slot // 2] = frac
    front = np.isfinite(r) & (r > 0.05)
    if front.any():
        feats[6] = min(float(r[front].min()), max_range) / max_range
    bins = scan_bins(r, angle_min, angle_increment, num_bins, max_range)
    return np.concatenate([bins, feats]).astype(np.float32)


def episode_scan_features(scan):
    n = len(scan)
    if n == 0:
        return np.zeros(NUM_BINS + 7, dtype=np.float32)
    return scan_geometry(scan, -np.pi, 2.0 * np.pi / n)
