
"""Asynchronous slow-system advice for a local recovery; never a stop gate."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import time

import h5py
import numpy as np

from scripts.research.v8_topology.slow_agent import DeepSeekVision


class MissionReview:
    """Attach visual advice to a decision that remains owned by the local stack.

    The VLM may report ``obstacle=可见`` or ``target=不一致``.  Those are
    observations for the audit log and for the slow system's next decision;
    they never veto a local rejoin and never command a hold.  Protective stops
    are owned exclusively by :class:`v8_p2.safety_gate.SafetyGate`, driven by a
    fresh ``/scan``.
    """

    def __init__(self, memory, output, baseline):
        self.bank = memory.bank
        self.api = DeepSeekVision(timeout=7.)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.output = Path(output)
        self.pending = None
        self.verdict = None
        self.sequence = 0
        self.vetoed = False              # kept for replay-schema compatibility
        self.baseline = Path(baseline)
        self._last_stamp = None
        self._last_record = None
        with h5py.File(self.baseline) as archive:
            if archive.attrs["scene_id"] != self.bank.meta["scene_id"] or not archive.attrs["success"]:
                raise ValueError("historical episode scene or outcome mismatch")
            self.baseline_poses = archive["odom_at_img"][:, :3].astype(float)

    def reference(self, pose):
        distance = np.linalg.norm(self.bank.poses[:, :2]-pose[:2],axis=1)
        angle = np.abs((self.bank.poses[:, 2]-pose[2]+math.pi) % math.tau-math.pi)
        choices = np.flatnonzero((distance <= 2.) & (angle <= .9) & np.isfinite(distance))
        old = self.baseline_poses
        dist = np.linalg.norm(old[:, :2]-pose[:2],axis=1)
        yaw = np.abs((old[:, 2]-pose[2]+np.pi) % (2*np.pi)-np.pi)
        near = np.flatnonzero((dist <= 1.2) & (yaw <= .65))
        if len(near):
            frame = int(near[np.argmin(dist[near]+.8*yaw[near])])
            return dict(id=f"baseline/{frame}", archive=str(self.baseline), source_frame=frame,
                        pose=old[frame].tolist())
        if len(choices):
            return self.bank.rows[choices[np.argmin(distance[choices]+.8*angle[choices])]]
        return None

    def _poll(self, stamp, record):
        if self.pending is None:
            return
        if not self.pending.done():
            return
        result = self.pending.result()
        self.pending = None
        self.verdict = result
        elapsed = time.monotonic()-self.started
        advised_hold = bool(result.get("status") == "advice"
                            and (result.get("target") == "不一致" or result.get("obstacle") == "可见"))
        # Audit only.  This field must never feed a controller hold.
        record(stamp, "cloud_response", sequence=self.sequence, elapsed_wall_s=elapsed,
               result=result, decision="advice_only", advised_hold=advised_hold,
               adopted=False, safety_owner="local_scan")

    def ready(self, node, stamp, pose, candidate, record, context):
        """Submit/poll advice, but always allow the local rejoin to proceed."""
        self._last_stamp, self._last_record = stamp, record
        self._poll(stamp, record)
        if self.verdict is not None or self.pending is not None:
            return True
        row = self.reference(pose)
        if not self.api.key or row is None or not node.rec.t or abs(node.rec.t[-1]-stamp) > .65:
            reason = ("missing_credential" if not self.api.key else "missing_paired_images")
            record(stamp, "cloud_skipped", reason=reason, adopted=False, safety_owner="local_scan")
            self.verdict = {"status": "unavailable", "reason": reason}
            return True
        now_jpeg = bytes(node.rec.rgb_jpeg[-1])
        with h5py.File(row["archive"]) as archive:
            saved_jpeg = bytes(archive["rgb_jpeg"][row["source_frame"]])
        self.sequence += 1
        key = f"cloud_{self.sequence:02}"
        (self.output/(key+"_current.jpg")).write_bytes(now_jpeg)
        (self.output/(key+"_history.jpg")).write_bytes(saved_jpeg)
        self.started = time.monotonic()
        self.context = dict(context, sequence=self.sequence, goal=list(candidate.pose),
                            live_clearance_m=candidate.min_clearance_m,
                            current_pose=list(pose), history_pose=row["pose"], keyframe=row["id"],
                            image_order=["当前现场", "历史参考"],
                            responsibility="只提供观察建议，不控制停车；下层 LiDAR 安全门独立决定 hold。",
                            question=("描述当前地头与历史参考是否一致，以及候选前进方向是否有明确障碍。"
                                      "路旁树木、远处地标不算；看不清时标记无法判断。云端结果不会直接触发停车。"))
        self.pending = self.pool.submit(self.api.verify, self.context, (now_jpeg, saved_jpeg))
        record(stamp, "cloud_request", model=self.api.model, evidence=self.context,
               current_image=key+"_current.jpg", historical_image=key+"_history.jpg",
               decision="advice_only", safety_owner="local_scan")
        return True

    def consume(self, stamp, record, goal):
        self._last_stamp, self._last_record = stamp, record
        self._poll(stamp, record)
        if self.pending is not None and not self.pending.done():
            record(stamp, "cloud_pending", sequence=self.sequence, adopted=False,
                   goal=list(goal), safety_owner="local_scan",
                   reason="local rejoin does not wait for cloud latency")
            return
        result = self.verdict or {}
        advised_hold = bool(result.get("status") == "advice"
                            and (result.get("target") == "不一致" or result.get("obstacle") == "可见"))
        record(stamp, "cloud_adoption", sequence=self.sequence, adopted=False,
               advised_hold=advised_hold, goal=list(goal), safety_owner="local_scan",
               reason="supporting_evidence" if not advised_hold else "local_stack_kept_authority")
        self.verdict = None

    def close(self):
        # Collect a late response for the audit log, but never turn it into a
        # command or a hold.  A 7 s provider timeout is the upper bound.
        if self.pending is not None and self._last_record is not None:
            try:
                self.pending.result(timeout=7.5)
                self._poll(self._last_stamp, self._last_record)
            except Exception:
                pass
        self.pool.shutdown(wait=False, cancel_futures=True)
