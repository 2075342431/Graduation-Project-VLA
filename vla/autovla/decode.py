"""AutoVLA action token -> 局部轨迹解码（端点语义）。

本仓 codebook 的每个 token 是 0.5 s 原语（6 个 0.1 s 位姿）。训练时
AutoVLA 用 token 末端轮廓匹配 0.5 s 后的 GT 位姿，因此推理也取末端轮廓，
按顺序拼接成 5 s（10 个 token）轨迹。不要用 AutoVLA 自带的 rollout：
它按 3 s/token 展开，与我们的 0.5 s 原语不一致。
"""

import pickle
from pathlib import Path

import numpy as np

DEFAULT_CODEBOOK = Path(__file__).resolve().parent / "ranger_codebook.npz"


class _NumpyUnpickler(pickle.Unpickler):
    """只允许 numpy 数组重建，防止加载第三方 pickle 时执行任意代码。"""

    _ALLOWED = {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"codebook pickle 含未授权对象: {module}.{name}")


def load_codebook(path=DEFAULT_CODEBOOK):
    p = Path(path)
    npz = p.with_suffix(".npz")
    if npz.exists():
        return np.asarray(np.load(npz)["veh"], dtype=np.float32)
    with open(p, "rb") as f:
        return np.asarray(_NumpyUnpickler(f).load()["token_all"]["veh"], dtype=np.float32)


def token_endpoint(contour):
    """token 末端轮廓 -> (x, y, yaw)，ego 起始系。"""
    last = contour[-1]
    center = last.mean(axis=0)
    fwd = last[0] - last[3]
    return center, float(np.arctan2(fwd[1], fwd[0]))


def decode(token_ids, codebook, start=(0.0, 0.0, 0.0)):
    """按顺序拼接 token，返回 [N, 3] (x, y, yaw)，起点系。"""
    x, y, yaw = start
    poses = []
    for tid in token_ids:
        c, h = token_endpoint(codebook[int(tid)])
        gx = x + c[0] * np.cos(yaw) - c[1] * np.sin(yaw)
        gy = y + c[0] * np.sin(yaw) + c[1] * np.cos(yaw)
        yaw = yaw + h
        x, y = gx, gy
        poses.append((x, y, yaw))
    return np.asarray(poses, dtype=np.float32)


if __name__ == "__main__":
    kb = load_codebook()
    stop = decode([0] * 10, kb)
    straight = decode([1] * 10, kb)
    turn = decode([40] * 10, kb)
    print("codebook", kb.shape)
    print("stop end", stop[-1])
    print("token1 end", straight[-1])
    print("token40 end", turn[-1])
