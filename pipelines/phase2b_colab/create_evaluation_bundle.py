from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    phase1_root = Path(args.phase1_root).expanduser().resolve()
    phase2b = phase1_root / "Phase2_CKKS" / "Phase2B"
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else phase1_root.parent
        / "Adaptive_CKKS_InSDN_Phase2B_Evaluation_Bundle.zip"
    )

    relative_files = [
        "phase2b_gate.json",
        "tables/context_validation.csv",
        "tables/linear_fidelity_summary.csv",
        "tables/square_fidelity_summary.csv",
        "tables/linear_packing_summary.csv",
        "tables/square_packing_summary.csv",
        "tables/linear_context_acceptance.csv",
        "tables/square_context_acceptance.csv",
        "final_profiles/selected_ckks_profiles.json",
        "01_profiles/frozen_profiles.json",
        "01_profiles/plaintext_profile_metrics.json",
        "manifests/environment.json",
        "manifests/run_summary.json",
        "logs/phase2b.log",
    ]

    included = []
    missing = []
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for relative in relative_files:
            path = phase2b / relative
            if path.exists():
                archive.write(
                    path,
                    arcname=f"Phase2B/{relative}",
                )
                included.append(relative)
            else:
                missing.append(relative)

    print("Bundle:", output)
    print("Included:")
    for item in included:
        print(" +", item)
    print("Missing:")
    for item in missing:
        print(" -", item)


if __name__ == "__main__":
    main()
