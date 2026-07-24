from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from adaptive_ckks_pipeline.config import PipelineConfig
from adaptive_ckks_pipeline.runner import PipelineRunner


def mount_drive() -> None:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except Exception as exc:
        print(f"[runner] Google Drive mount skipped: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Adaptive CKKS InSDN Colab pipeline."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--no-mount-drive", action="store_true")
    parser.add_argument("--force-section", default=None)
    parser.add_argument("--stop-after", default=None)
    parser.add_argument("--run-ckks-smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mi-sample-size", type=int, default=100000)
    parser.add_argument("--split-block-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=40)
    args = parser.parse_args()

    if not args.no_mount_drive:
        mount_drive()

    config = PipelineConfig(
        data_root=Path(args.data_root).expanduser(),
        project_root=Path(args.project_root).expanduser(),
        seed=args.seed,
        mi_sample_size=args.mi_sample_size,
        split_block_size=args.split_block_size,
        max_epochs=args.max_epochs,
        run_ckks_smoke_test=args.run_ckks_smoke_test,
    )
    runner = PipelineRunner(
        config=config,
        force_section=args.force_section,
        stop_after=args.stop_after,
    )
    result = runner.run()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
