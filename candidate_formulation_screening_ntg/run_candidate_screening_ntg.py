"""Run strict-ternary candidate generation and n/Tg screening in one command."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parent


def resolve_from_project(path: Path, project_root: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def run_stage(script: Path, arguments: list[str]) -> None:
    subprocess.run([sys.executable, str(script), *arguments], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate strict-ternary n/Tg snapshots and screen candidates."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=MODULE_ROOT.parent,
        help="Main project root. Defaults to the parent of this module.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODULE_ROOT / "output",
        help="Module output directory. Defaults to this module's output directory.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = resolve_from_project(args.output_dir, project_root).resolve()
    candidate_dir = output_dir / "generated_candidate_snapshots"

    run_stage(
        MODULE_ROOT / "generate_candidate_snapshots.py",
        [
            "--project-root",
            str(project_root),
            "--output-dir",
            str(candidate_dir),
        ],
    )
    run_stage(
        MODULE_ROOT / "run_strict_ternary_ntg.py",
        [
            "--project-root",
            str(project_root),
            "--candidate-dir",
            str(candidate_dir),
            "--output-dir",
            str(output_dir),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
