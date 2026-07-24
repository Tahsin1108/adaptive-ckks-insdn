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
        print(f"[bootstrap] Google Drive mount skipped: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--no-mount-drive", action="store_true")
    parser.add_argument("--run-ckks-smoke-test", action="store_true")
    parser.add_argument("--stop-after", default=None)
    parser.add_argument("--force-section", default=None)
    args = parser.parse_args()

    if not args.no_mount_drive:
        mount_drive()

    requirements = Path(__file__).with_name("requirements_colab.txt")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)]
    )

    command = [
        sys.executable,
        str(Path(__file__).with_name("colab_run.py")),
        "--data-root", args.data_root,
        "--project-root", args.project_root,
        "--no-mount-drive",
    ]
    if args.run_ckks_smoke_test:
        command.append("--run-ckks-smoke-test")
    if args.stop_after:
        command.extend(["--stop-after", args.stop_after])
    if args.force_section:
        command.extend(["--force-section", args.force_section])

    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
