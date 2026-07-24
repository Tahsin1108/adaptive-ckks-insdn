from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from .checkpoints import CheckpointManager
from .ckks import create_context
from .config import Phase2BConfig
from .data import load_phase1_data
from .inference import (
    encrypted_linear_single,
    encrypted_square_single,
)
from .io_utils import sha256_file


def run_context_validation(
    config: Phase2BConfig,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    output = config.output_root / "02_context_validation"
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "context_validation.csv"
    signature = {
        **config.as_dict(),
        "processed_arrays_sha256": sha256_file(
            config.phase1_root / "shared" / "processed_arrays.npz"
        ),
    }
    if checkpoints.valid(
        "context_validation", signature, [result_path]
    ):
        logger.info("Context validation checkpoint valid; skipping.")
        return {"status": "skipped", "results": str(result_path)}

    data = load_phase1_data(config.phase1_root)
    rows = []
    for profile in (
        *config.linear_contexts,
        *config.square_contexts,
    ):
        logger.info("Validating context %s", profile.context_id)
        build = create_context(profile)
        row = dict(build.metadata)
        if build.context is not None:
            try:
                started = time.perf_counter()
                if profile.model_family == "linear":
                    encrypted, result = encrypted_linear_single(
                        build.context,
                        data.X_test[0, : data.L32.feature_count],
                        data.L32.weights,
                        data.L32.bias,
                    )
                    expected = data.L32.plain_test_logits[0]
                else:
                    encrypted, result = encrypted_square_single(
                        build.context,
                        data.X_test[0, : data.S16.feature_count],
                        data.S16.fc1_weight,
                        data.S16.fc1_bias,
                        data.S16.fc2_weight,
                        data.S16.fc2_bias,
                    )
                    expected = data.S16.plain_test_logits[0]
                decrypted = float(result.decrypt()[0])
                row.update(
                    {
                        "smoke_success": True,
                        "smoke_seconds": time.perf_counter() - started,
                        "smoke_plain_logit": float(expected),
                        "smoke_decrypted_logit": decrypted,
                        "smoke_abs_error": abs(
                            decrypted - float(expected)
                        ),
                        "smoke_input_ciphertext_bytes": len(
                            encrypted.serialize()
                        ),
                        "smoke_output_ciphertext_bytes": len(
                            result.serialize()
                        ),
                    }
                )
            except Exception as exc:
                row.update(
                    {
                        "smoke_success": False,
                        "smoke_error": repr(exc),
                    }
                )
        else:
            row["smoke_success"] = False
        rows.append(row)

    pd.DataFrame(rows).to_csv(result_path, index=False)
    checkpoints.mark(
        "context_validation",
        signature,
        [result_path],
        metadata={
            "contexts_tested": len(rows),
            "smoke_successes": sum(
                bool(row.get("smoke_success")) for row in rows
            ),
        },
    )
    return {"status": "completed", "results": str(result_path)}
