from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def mount_drive() -> None:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except Exception as exc:
        print(f"[bootstrap] Drive mount skipped: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--preset", choices=["quick", "full"], default="quick")
    parser.add_argument("--no-mount-drive", action="store_true")
    parser.add_argument("--stop-after", default=None)
    parser.add_argument("--force-section", default=None)
    parser.add_argument("--force-all", action="store_true")
    args = parser.parse_args()

    if not args.no_mount_drive:
        mount_drive()

    requirements = Path(__file__).with_name("requirements_phase2b.txt")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)]
    )

    command = [
        sys.executable,
        str(Path(__file__).with_name("phase2b_run.py")),
        "--phase1-root", args.phase1_root,
        "--preset", args.preset,
        "--no-mount-drive",
    ]
    if args.output_root:
        command.extend(["--output-root", args.output_root])
    if args.stop_after:
        command.extend(["--stop-after", args.stop_after])
    if args.force_section:
        command.extend(["--force-section", args.force_section])
    if args.force_all:
        command.append("--force-all")

    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
