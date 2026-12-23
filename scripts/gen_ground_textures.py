"""生成可平铺的地面纹理与天空经纬图（无外部素材依赖）。

输出到 assets/textures/：
    soil_basecolor.png / soil_normal.png / soil_roughness.png
    grass_basecolor.png / grass_normal.png / grass_roughness.png
    sky_latlong.png

用法：
    /isaac-sim/python.sh scripts/gen_ground_textures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "assets" / "textures"


def _tileable_resize(grid: np.ndarray, h: int, w: int, tile_x: bool = True,
                     tile_y: bool = True) -> np.ndarray:
    gy, gx = grid.shape
    reps_y = 3 if tile_y else 1
    reps_x = 3 if tile_x else 1
    big = np.tile(grid, (reps_y, reps_x))
    big = cv2.resize(big, (w * reps_x, h * reps_y), interpolation=cv2.INTER_CUBIC)
    y0 = h if tile_y else 0
    x0 = w if tile_x else 0
    return big[y0:y0 + h, x0:x0 + w]


def periodic_noise(h: int, w: int, freq: int, seed: int,
                   tile_x: bool = True, tile_y: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq)).astype(np.float32)
    out = _tileable_resize(grid, h, w, tile_x=tile_x, tile_y=tile_y)
    out -= out.min()
    out /= max(out.max(), 1e-6)
    return out


def fbm(h: int, w: int, octaves: list[tuple[int, float]], seed: int,
        tile_x: bool = True, tile_y: bool = True) -> np.ndarray:
    acc = np.zeros((h, w), np.float32)
    for i, (freq, weight) in enumerate(octaves):
        acc += weight * periodic_noise(h, w, freq, seed + 17 * i, tile_x, tile_y)
    acc -= acc.min()
    acc /= max(acc.max(), 1e-6)
    return acc


def normal_from_height(height: np.ndarray, strength: float) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(height)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    out = np.stack([nx / norm, ny / norm, nz / norm], axis=-1)
    return ((out * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)


def save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise SystemExit(f"failed to write {path}")
    print(f"  {path.relative_to(ROOT)}  {img.shape[1]}x{img.shape[0]}")


def soil_textures(out: Path, size: int = 1024) -> None:
    h = w = size
    coarse = fbm(h, w, [(4, 0.46), (8, 0.27), (16, 0.16), (32, 0.11)], seed=11)
    fine = fbm(h, w, [(48, 0.32), (96, 0.30), (160, 0.22), (260, 0.16)], seed=23)
    height = 0.62 * coarse + 0.38 * fine

    lo = np.array([0.20, 0.125, 0.070], np.float32)
    hi = np.array([0.44, 0.31, 0.19], np.float32)
    rgb = lo[None, None, :] + (hi - lo)[None, None, :] * height[..., None]

    clod = np.clip((height - 0.58) / 0.20, 0, 1)[..., None]
    rgb += clod * np.array([0.065, 0.042, 0.020], np.float32)[None, None, :]
    damp = np.clip((0.38 - height) / 0.22, 0, 1)[..., None]
    rgb -= damp * np.array([0.035, 0.022, 0.012], np.float32)[None, None, :]

    moss = fbm(h, w, [(3, 0.55), (7, 0.30), (14, 0.15)], seed=41)
    moss_mask = np.clip((moss - 0.62) / 0.20, 0, 1)[..., None] * 0.35
    rgb = rgb * (1.0 - moss_mask) + np.array([0.10, 0.16, 0.045], np.float32)[None, None, :] * moss_mask

    # 秸秆/枯叶碎屑：画在独立层上做 alpha 混合，边缘复制保证可平铺
    straw = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    rng = np.random.default_rng(7)
    for _ in range(1500):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(3, 11)
        dx, dy = np.cos(ang) * length * 0.5, np.sin(ang) * length * 0.5
        color = rng.uniform(0.28, 0.46, 3).astype(np.float32)
        color[:2] *= np.array([1.0, 0.92], np.float32)
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                p0 = (int(cx + ox - dx), int(cy + oy - dy))
                p1 = (int(cx + ox + dx), int(cy + oy + dy))
                cv2.line(alpha, p0, p1, 1.0, 1, cv2.LINE_AA)
                cv2.line(straw, p0, p1, color.tolist(), 1, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.5)[..., None] * 0.55
    rgb = rgb * (1.0 - alpha) + straw * alpha
    rgb = cv2.GaussianBlur(rgb, (0, 0), 0.45)
    base = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    save(out / "soil_basecolor.png", cv2.cvtColor(base, cv2.COLOR_RGB2BGR))

    normal = normal_from_height(height + 0.15 * fine, strength=3.2)
    save(out / "soil_normal.png", cv2.cvtColor(normal, cv2.COLOR_RGB2BGR))

    rough = (0.86 + 0.10 * height + 0.03 * fine).clip(0, 1)
    save(out / "soil_roughness.png", (rough * 255).astype(np.uint8))


def grass_textures(out: Path, size: int = 1024) -> None:
    h = w = size
    patch = fbm(h, w, [(3, 0.42), (6, 0.28), (12, 0.18), (24, 0.12)], seed=101)
    blades = fbm(h, w, [(96, 0.30), (180, 0.28), (300, 0.24), (500, 0.18)], seed=113)
    height = 0.55 * patch + 0.45 * blades

    green_lo = np.array([0.10, 0.22, 0.06], np.float32)
    green_hi = np.array([0.27, 0.45, 0.15], np.float32)
    dry = np.array([0.38, 0.34, 0.14], np.float32)
    rgb = green_lo[None, None, :] + (green_hi - green_lo)[None, None, :] * height[..., None]
    dry_mask = np.clip((patch - 0.55) / 0.22, 0, 1)[..., None] * 0.55
    rgb = rgb * (1.0 - dry_mask) + dry[None, None, :] * dry_mask

    dark_streak = np.clip((blades - 0.62) / 0.22, 0, 1)[..., None] * 0.18
    rgb -= dark_streak * np.array([0.02, 0.03, 0.01], np.float32)[None, None, :]

    # 少量小白花/黄花的远景色斑，近看仍由 3D 植被提供花
    rng = np.random.default_rng(131)
    for _ in range(420):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        color = (0.78, 0.80, 0.62) if rng.random() < 0.7 else (0.75, 0.62, 0.18)
        cv2.circle(rgb, (cx, cy), int(rng.integers(1, 3)), color, -1, cv2.LINE_AA)
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                cv2.circle(rgb, (cx + ox, cy + oy), 1, color, -1, cv2.LINE_AA)
    rgb = cv2.GaussianBlur(rgb, (0, 0), 0.5)
    save(out / "grass_basecolor.png",
         cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    normal = normal_from_height(height + 0.2 * blades, strength=2.0)
    save(out / "grass_normal.png", cv2.cvtColor(normal, cv2.COLOR_RGB2BGR))

    rough = (0.80 + 0.12 * height + 0.04 * blades).clip(0, 1)
    save(out / "grass_roughness.png", (rough * 255).astype(np.uint8))


def sky_texture(out: Path, w: int = 2048, h: int = 1024) -> None:
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    zenith = np.array([0.16, 0.34, 0.70], np.float32)
    horizon = np.array([0.72, 0.83, 0.93], np.float32)
    ground = np.array([0.66, 0.76, 0.84], np.float32)
    sky_t = np.clip(v / 0.52, 0, 1) ** 0.55
    rgb = zenith[None, :] + (horizon - zenith)[None, :] * sky_t
    below = np.clip((v - 0.52) / 0.48, 0, 1)
    rgb = rgb * (1.0 - below) + ground[None, :] * below
    rgb = np.broadcast_to(rgb[:, None, :], (h, w, 3)).copy()

    # 只在经度方向平铺的云层，避免接缝
    cloud = np.zeros((h, w), np.float32)
    for i, (freq, weight) in enumerate([(7, 0.50), (15, 0.30), (31, 0.20)]):
        grid = np.random.default_rng(211 + i).random((max(3, freq // 2), freq)).astype(np.float32)
        big = np.tile(grid, (1, 3))
        big = cv2.resize(big, (w * 3, h), interpolation=cv2.INTER_CUBIC)
        layer = big[:, w:2 * w]
        cloud += weight * layer
    cloud = cv2.GaussianBlur(cloud, (0, 0), 3.0)
    cloud -= cloud.min()
    cloud /= max(cloud.max(), 1e-6)
    band = np.exp(-((v - 0.30) / 0.16) ** 2)
    alpha = np.clip((cloud - 0.58) / 0.26, 0, 1) * band * 0.30
    cloud_col = np.array([0.93, 0.95, 0.97], np.float32)
    rgb = rgb * (1.0 - alpha[..., None]) + cloud_col[None, None, :] * alpha[..., None]

    haze = np.exp(-((v - 0.52) / 0.045) ** 2) * 0.12
    rgb = rgb * (1.0 - haze[..., None]) + np.array([0.88, 0.90, 0.88], np.float32)[None, None, :] * haze[..., None]
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    save(out / "sky_latlong.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    if args.force or not (out / "soil_basecolor.png").exists():
        soil_textures(out, args.size)
    if args.force or not (out / "grass_basecolor.png").exists():
        grass_textures(out, args.size)
    if args.force or not (out / "sky_latlong.png").exists():
        sky_texture(out)
    print(f"[textures] -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
