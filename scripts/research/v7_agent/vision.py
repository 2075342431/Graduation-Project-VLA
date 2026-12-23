"""Match fresh camera observations and corroborate them with AMCL poses."""

import json
import math
from pathlib import Path

import numpy as np

from encode import DEFAULT_MODEL, image_embeddings, load_vision, sha256


class LandmarkBank:
    """Compare a frozen image vector and its pose with surveyed landmark views."""

    def __init__(self, memory_dir, references):
        self.references = references
        with np.load(memory_dir / "reference_embeddings.npz") as encoded:
            features = encoded["features"]
            metadata = json.loads(encoded["metadata"].item())
        self.checkpoint_sha256 = metadata["checkpoint_sha256"]
        self.features = {
            name: features[[item["frame"] for item in observations]]
            for name, observations in references.items()
        }
        calibration = json.loads((memory_dir / "retrieval_results.json").read_text())
        self.threshold = calibration["landmark_matching"]["image"]["threshold"]

    def scores_from_vector(self, query, pose):
        scores = {}
        for name, features in self.features.items():
            cosine = features @ query
            index = int(cosine.argmax())
            reference = self.references[name][index]
            mapped = reference["pose_map_xy_yaw"]
            scores[name] = {
                "cosine": float(cosine[index]), "reference": reference["frame"],
                "distance_m": math.dist(mapped[:2], pose[:2]),
                "heading_deg": math.degrees(abs(math.remainder(mapped[2] - pose[2], math.tau))),
            }
        return scores


class FrameMatcher(LandmarkBank):
    """Encode one current photograph and use the surveyed landmark bank."""

    def __init__(self, memory_dir, references, device):
        super().__init__(memory_dir, references)
        model_path = Path(DEFAULT_MODEL)
        if sha256(model_path / "model.safetensors") != self.checkpoint_sha256:
            raise ValueError("实时图像与参考向量的编码器权重不一致")
        self.device = device
        self.model, self.processor = load_vision(model_path, device)

    def scores(self, jpeg, pose):
        query, = image_embeddings(self.model, self.processor, [jpeg], self.device)
        return self.scores_from_vector(query, pose)


def matches_target(scores, target, threshold, config):
    best = max(scores, key=lambda name: scores[name]["cosine"])
    candidate = scores[target]
    return (
        best == target and candidate["cosine"] >= threshold
        and candidate["distance_m"] <= config["reference_max_distance_m"]
        and candidate["heading_deg"] <= config["reference_max_heading_deg"]
    )


class VisualConfirmation:
    def __init__(self, memory_dir, references, config, target, device):
        self.target = target
        self.config = config["visual_confirmation"]
        self.matcher = FrameMatcher(memory_dir, references, device)
        self.threshold = self.matcher.threshold
        self.records = []
        self.last_frame = -1
        self.streak = 0
        self.last_positive = None
        self.confirmed_at = None

    def observe(self, record, localization):
        frame = len(record.t) - 1
        if frame <= self.last_frame:
            return
        self.last_frame = frame
        stamp = record.t[frame]
        age = abs(stamp - localization[0]) if localization is not None else None
        if age is None or age > self.config["max_localization_age_s"]:
            self.streak = 0
            self.records.append({"frame": frame, "time_s": stamp, "match": False, "reason": "amcl_stale"})
            return
        pose = localization[1:]
        scores = self.matcher.scores(record.rgb_jpeg[frame].tobytes(), pose)
        best = max(scores, key=lambda name: scores[name]["cosine"])
        matched = matches_target(scores, self.target, self.threshold, self.config)
        if matched:
            continuous = self.last_positive is not None and stamp - self.last_positive <= self.config["max_frame_gap_s"]
            self.streak = self.streak + 1 if continuous else 1
            self.last_positive = stamp
            if self.confirmed_at is None and self.streak >= self.config["required_consecutive_frames"]:
                self.confirmed_at = stamp
        else:
            self.streak = 0
        self.records.append({
            "frame": frame, "time_s": stamp, "amcl_pose": list(pose), "amcl_age_s": age,
            "best": best, "scores": scores, "match": matched, "streak": self.streak,
        })

    def summary(self):
        return {
            "confirmed": self.confirmed_at is not None, "confirmed_at_sim_s": self.confirmed_at,
            "threshold": self.threshold, "required_consecutive_frames": self.config["required_consecutive_frames"],
            "frames": len(self.records), "positive_frames": sum(item["match"] for item in self.records),
        }
