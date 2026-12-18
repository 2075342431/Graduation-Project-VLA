"""Export one deterministic v4.episode.v1 frame as an OmniVLA .npz sample."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vla.data.omnivla_contract import (  # noqa: E402
    DEFAULT_ACTION_INTERVAL_S,
    DEFAULT_TARGET_OFFSET_S,
    build_omnivla_samples,
    export_omnivla_sample_npz,
    validate_omnivla_sample,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="Path to a v4.episode.v1 HDF5 episode")
    parser.add_argument("--output", required=True, help="Destination .npz file")
    parser.add_argument("--frame", type=int, default=0, help="Observation frame index")
    parser.add_argument("--target-frame", type=int, default=None,
                        help="Explicit future target frame index")
    parser.add_argument("--target-offset", type=float, default=DEFAULT_TARGET_OFFSET_S,
                        help="Future target offset in seconds when --target-frame is omitted")
    parser.add_argument("--interval", type=float, default=DEFAULT_ACTION_INTERVAL_S,
                        help="Interval between the 8 supervised waypoints")
    parser.add_argument("--allow-legacy", action="store_true",
                        help="Explicitly allow a legacy episode without schema_version")
    args = parser.parse_args()

    samples = build_omnivla_samples(
        args.source,
        frame_indices=[args.frame],
        target_frame_index=args.target_frame,
        target_offset_s=args.target_offset,
        action_interval_s=args.interval,
        allow_legacy=args.allow_legacy,
    )
    sample = samples[0]
    output = export_omnivla_sample_npz(
        sample, args.output, allow_legacy=args.allow_legacy)
    summary = validate_omnivla_sample(sample)
    print(f"sample={output}")
    print(f"frame={sample.frame_index} target={sample.target_frame_index} "
          f"actions_shape={summary['actions_shape']} goal_pose_shape={summary['goal_pose_shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
