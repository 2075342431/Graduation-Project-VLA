"""Create a unique experiment output directory readable through the mount."""

import argparse
import os
import stat
import tempfile
from pathlib import Path


def create_experiment_dir(parent: Path, prefix: str) -> Path:
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("实验目录前缀必须是单个名称")
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    # mkdtemp starts at 0700. Keep the setgid bit inherited from the mount.
    path.chmod(0o755 | (path.stat().st_mode & stat.S_ISGID))
    return path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="在挂载目录创建唯一、可读的实验输出目录")
    parser.add_argument("prefix", help="实验目录名前缀，例如 orchard_t1_")
    parser.add_argument("--parent", type=Path, default=root / "data" / "qa")
    args = parser.parse_args()
    try:
        os.umask(0o022)
        args.parent.mkdir(parents=True, exist_ok=True)
        print(create_experiment_dir(args.parent, args.prefix).resolve())
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
