"""Unified CLI launcher for SousArm101 demos.

Usage examples:
  python -u scripts/run_demo.py --task stir --dry-run --record-mp4 docs/stir_demo.mp4
  python -u scripts/run_demo.py --task boilover
  python -u scripts/run_demo.py --task full --record-mp4 docs/stir_demo.mp4
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
STIR_SCRIPT = SCRIPTS_DIR / "run_cyberwave_stir_demo.py"
BOILOVER_SCRIPT = SCRIPTS_DIR / "run_cyberwave_wrist_demo.py"


def _build_stir_cmd(args: argparse.Namespace) -> list[str]:
    ctrl = args.controller or "rl"
    cmd = [
        sys.executable,
        "-u",
        str(STIR_SCRIPT),
        "--controller",
        ctrl,
        "--keep-alive-s",
        str(args.keep_alive_s),
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    if args.with_boilover:
        cmd.append("--with-boilover")
    if args.record_mp4 is not None:
        cmd.extend(["--record-mp4", str(args.record_mp4)])
    return cmd


def _build_boilover_cmd(args: argparse.Namespace) -> list[str]:
    ctrl = args.controller or "hybrid_rl"
    cmd = [
        sys.executable,
        "-u",
        str(BOILOVER_SCRIPT),
        "--controller",
        ctrl,
        "--keep-alive-s",
        str(args.keep_alive_s),
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SousArm101 boil-over shutoff, stirring, or both in sequence.")
    ap.add_argument("--task", choices=["boilover", "stir", "full"], required=True, help="Demo task to run.")
    ap.add_argument("--dry-run", action="store_true", help="Run locally without starting Cyberwave Cloud MuJoCo.")
    ap.add_argument("--record-mp4", type=pathlib.Path, default=None, help="Output MP4 path (forwarded to stir task).")
    ap.add_argument("--with-boilover", action="store_true", help="Enable burner/foam simulation during stir task.")
    ap.add_argument("--keep-alive-s", type=int, default=12, help="Seconds to keep Cloud sim alive after alert.")
    ap.add_argument(
        "--controller",
        type=str,
        default=None,
        help="Controller override (defaults: 'hybrid_rl' for boilover, 'rl' for stir).",
    )
    args = ap.parse_args()

    if args.task == "full" and args.controller is not None:
        ap.error("--controller cannot be shared across --task full; omit it to use task defaults.")

    cmds: list[tuple[str, list[str]]] = []
    if args.task in ("stir", "full"):
        cmds.append(("stir", _build_stir_cmd(args)))
    if args.task in ("boilover", "full"):
        cmds.append(("boilover", _build_boilover_cmd(args)))

    for name, cmd in cmds:
        print(f"=== Running task: {name} ===\n  {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
