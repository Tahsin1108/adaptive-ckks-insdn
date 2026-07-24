from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from phase2a.config import Phase2AConfig
from phase2a.runner import Phase2ARunner


def mount_drive() -> None:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except Exception as exc:
        print(f"[runner] Drive mount skipped: {exc}")


def parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(
        int(item.strip())
        for item in value.split(",")
        if item.strip()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 2A validation for Adaptive CKKS InSDN."
    )
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--no-mount-drive", action="store_true")
    parser.add_argument("--include-square-ablation", action="store_true")
    parser.add_argument("--split-seeds", default="42,52,62,72,82")
    parser.add_argument("--feature-counts", default="24,32")
    parser.add_argument("--force-section", default=None)
    parser.add_argument(
        "--stop-after",
        choices=["port_ablation", "grouped_validation", "report"],
        default=None,
    )
    parser.add_argument("--mi-sample-size", type=int, default=100000)
    parser.add_argument("--correlation-threshold", type=float, default=0.995)
    parser.add_argument("--max-epochs", type=int, default=35)
    args = parser.parse_args()

    if not args.no_mount_drive:
        mount_drive()

    phase1_root = Path(args.phase1_root).expanduser().resolve()
    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else phase1_root / "Phase2_CKKS"
    )

    config = Phase2AConfig(
        phase1_root=phase1_root,
        output_root=output_root,
        split_seeds=parse_int_tuple(args.split_seeds),
        feature_counts=parse_int_tuple(args.feature_counts),
        include_square_ablation=args.include_square_ablation,
        mi_sample_size=args.mi_sample_size,
        correlation_threshold=args.correlation_threshold,
        max_epochs=args.max_epochs,
    )
    result = Phase2ARunner(
        config=config,
        force_section=args.force_section,
        stop_after=args.stop_after,
    ).run()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
