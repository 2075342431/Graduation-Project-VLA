"""Render the right-side recheck from synchronized archived camera frames."""
import json
import math
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import h5py
import numpy as np

root = Path(sys.argv[1])
out = root / "t3_fresh_right_recheck.mp4"
with ExitStack() as stack:
    clips = []
    for arm in ("Aplus", "Bmatched", "Near"):
        file = stack.enter_context(h5py.File(root/"orchard_s000"/f"fresh_right_{arm}.h5"))
        rows = [json.loads(line) for line in file["ticks"].asstr()[:]]
        task = json.loads(file.attrs["task_config"])
        clips.append((arm, file["rgb"], rows, np.array([r["sim_s"] for r in rows]), task["goal"][:2]))
    w, h = 384, 216
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 12, (w*len(clips), h+64))
    if not writer.isOpened():
        raise RuntimeError("无法写出 MP4")
    try:
        for t in np.arange(0, max(c[3][-1] for c in clips)+.03, 1/12):
            panels = []
            for arm, rgb, rows, ts, goal in clips:
                i = int(np.clip(np.searchsorted(ts, t, side="right")-1, 0, len(ts)-1))
                panel = np.zeros((h+64,w,3), dtype=np.uint8)
                panel[:h] = cv2.cvtColor(cv2.resize(rgb[i],(w,h)),cv2.COLOR_RGB2BGR)
                row = rows[i]
                p = row["stop_probability"]
                distance = math.dist(row["pose_xy_yaw"][:2], goal)
                status = row["stop_reason"] or f"P(Stop)={p:.3f}"
                for n, line in enumerate((f"{arm}    Sim {ts[i]:5.1f} s   {status}",
                            f"goal {distance:4.2f} m   v {row['vx_vy_w'][0]:4.2f} m/s")):
                    cv2.putText(panel,line,(10,h+21+n*24),cv2.FONT_HERSHEY_SIMPLEX,
                                .48,(225,240,231),1,cv2.LINE_AA)
                panels.append(panel)
            writer.write(np.hstack(panels))
    finally:
        writer.release()
capture = cv2.VideoCapture(str(out))
assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) > 120
capture.release()
