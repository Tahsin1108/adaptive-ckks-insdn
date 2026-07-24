from __future__ import annotations

import json
import math
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from ..config import PipelineConfig
from ..paths import PipelinePaths
from ..utils.checkpoint import CheckpointManager
from ..utils.io_utils import atomic_json_dump, sha256_file
from ..utils.metrics import probability_to_logit
from ..utils.repro import build_file_manifest
from .section_05_neural import ShallowMLP


SECTION = "section_06_export"


def run(
    config: PipelineConfig,
    paths: PipelinePaths,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    linear_export_path = paths.export / "best_linear_export.npz"
    square_export_path = paths.export / "best_square_mlp_export.npz"
    profile_path = paths.export / "adaptive_profile_candidates.json"
    family_audit_path = paths.export / "square_mlp_family_audit.csv"
    gate_path = paths.export / "phase1_gate.json"
    smoke_path = paths.export / "linear_ckks_smoke_test.json"

    input_paths = {
        "processed_arrays": paths.shared / "processed_arrays.npz",
        "best_linear_bundle": paths.linear / "best_linear_bundle.joblib",
        "best_square_metadata": paths.neural / "best_square.json",
    }
    payload = {
        **config.as_serializable_dict(),
        "input_sha256": {
            name: sha256_file(path)
            for name, path in input_paths.items()
        },
    }
    required = [
        linear_export_path,
        square_export_path,
        profile_path,
        family_audit_path,
        gate_path,
        smoke_path,
    ]
    if checkpoints.is_valid(SECTION, payload, required):
        logger.info("%s checkpoint valid; skipping.", SECTION)
        return {"status": "skipped", "phase1_gate": str(gate_path)}

    arrays = np.load(
        paths.shared / "processed_arrays.npz",
        allow_pickle=True,
    )
    X_test = arrays["X_test"]
    y_test = arrays["y_test"]
    family_test = arrays["family_test"]
    feature_names = arrays["selected_feature_names"].tolist()

    linear_bundle = joblib.load(
        paths.linear / "best_linear_bundle.joblib"
    )
    linear_model = linear_bundle["model"]
    linear_feature_count = int(
        linear_bundle["feature_count"]
    )
    linear_threshold = float(
        linear_bundle["threshold_macro_f1"]
    )
    linear_coef = (
        linear_model.coef_.reshape(-1).astype(np.float64)
    )
    linear_intercept = (
        linear_model.intercept_.reshape(-1).astype(np.float64)
    )
    np.savez(
        linear_export_path,
        feature_names=np.array(
            feature_names[:linear_feature_count],
            dtype=object,
        ),
        coef=linear_coef,
        intercept=linear_intercept,
        threshold_probability=np.array([linear_threshold]),
        threshold_logit=np.array(
            [probability_to_logit(linear_threshold)]
        ),
    )
    numpy_linear_logits = (
        X_test[:, :linear_feature_count].astype(np.float64)
        @ linear_coef
        + float(linear_intercept[0])
    )
    sklearn_linear_logits = linear_model.decision_function(
        X_test[:, :linear_feature_count]
    )
    linear_export_error = float(
        np.max(
            np.abs(
                numpy_linear_logits - sklearn_linear_logits
            )
        )
    )

    best_square = json.loads(
        (paths.neural / "best_square.json")
        .read_text(encoding="utf-8")
    )
    square_key = str(best_square["model_key"])
    square_feature_count = int(best_square["feature_count"])
    square_hidden_dim = int(best_square["hidden_dim"])
    square_threshold = float(best_square["val_threshold"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    square_model = ShallowMLP(
        square_feature_count,
        square_hidden_dim,
        "square",
    ).to(device)
    square_model.load_state_dict(
        torch.load(
            paths.neural / f"{square_key}.pt",
            map_location=device,
        )
    )
    square_model.eval()

    state = {
        key: value.detach().cpu().numpy().astype(np.float64)
        for key, value in square_model.state_dict().items()
    }
    np.savez(
        square_export_path,
        feature_names=np.array(
            feature_names[:square_feature_count],
            dtype=object,
        ),
        fc1_weight=state["fc1.weight"],
        fc1_bias=state["fc1.bias"],
        fc2_weight=state["fc2.weight"],
        fc2_bias=state["fc2.bias"],
        threshold_probability=np.array([square_threshold]),
        threshold_logit=np.array(
            [probability_to_logit(square_threshold)]
        ),
    )

    sample_count = min(10000, len(X_test))
    sample = X_test[
        :sample_count,
        :square_feature_count,
    ].astype(np.float64)
    hidden = sample @ state["fc1.weight"].T + state["fc1.bias"]
    numpy_square_logits = (
        (hidden * hidden) @ state["fc2.weight"].T
        + state["fc2.bias"]
    ).reshape(-1)
    with torch.no_grad():
        torch_square_logits = (
            square_model(
                torch.from_numpy(
                    X_test[
                        :sample_count,
                        :square_feature_count,
                    ]
                ).to(device)
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    square_export_error = float(
        np.max(
            np.abs(
                numpy_square_logits - torch_square_logits
            )
        )
    )

    predictions = np.load(
        paths.neural / f"{square_key}_predictions.npz"
    )
    test_probabilities = predictions["test_probabilities"]
    test_predictions = (
        test_probabilities >= square_threshold
    ).astype(np.int8)

    rows = []
    for family in sorted(np.unique(family_test)):
        mask = family_test == family
        expected = y_test[mask]
        predicted = test_predictions[mask]
        rows.append({
            "attack_family": family,
            "count": int(mask.sum()),
            "error_rate": float(
                np.mean(expected != predicted)
            ),
            "mean_probability": float(
                np.mean(test_probabilities[mask])
            ),
            "attack_recall": (
                float(np.mean(predicted[expected == 1] == 1))
                if np.any(expected == 1)
                else None
            ),
            "normal_false_positive_rate": (
                float(np.mean(predicted == 1))
                if np.all(expected == 0)
                else None
            ),
        })
    pd.DataFrame(rows).to_csv(
        family_audit_path,
        index=False,
    )

    smoke = {
        "requested": config.run_ckks_smoke_test,
        "completed": False,
        "profile": {
            "poly_modulus_degree": 8192,
            "coeff_mod_bit_sizes": [60, 40, 40, 60],
            "global_scale": 2**40,
            "security_note": (
                "Validate with the installed SEAL/TenSEAL version."
            ),
        },
    }
    if config.run_ckks_smoke_test:
        try:
            import tenseal as ts
            context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree=8192,
                coeff_mod_bit_sizes=[60, 40, 40, 60],
            )
            context.global_scale = 2**40
            context.generate_galois_keys()

            x0 = X_test[
                0,
                :linear_feature_count,
            ].astype(np.float64)
            started = time.perf_counter()
            encrypted = ts.ckks_vector(
                context,
                x0.tolist(),
            )
            encryption_seconds = time.perf_counter() - started

            started = time.perf_counter()
            encrypted_logit = encrypted.dot(
                linear_coef.tolist()
            )
            encrypted_logit += float(linear_intercept[0])
            evaluation_seconds = time.perf_counter() - started

            started = time.perf_counter()
            decrypted_logit = float(
                encrypted_logit.decrypt()[0]
            )
            decryption_seconds = time.perf_counter() - started

            plain_logit = float(numpy_linear_logits[0])
            smoke.update({
                "completed": True,
                "plain_logit": plain_logit,
                "decrypted_logit": decrypted_logit,
                "absolute_logit_error": abs(
                    plain_logit - decrypted_logit
                ),
                "encryption_seconds": encryption_seconds,
                "evaluation_seconds": evaluation_seconds,
                "decryption_seconds": decryption_seconds,
                "input_ciphertext_bytes": len(
                    encrypted.serialize()
                ),
                "output_ciphertext_bytes": len(
                    encrypted_logit.serialize()
                ),
            })
        except Exception as exc:
            smoke["error"] = repr(exc)
    atomic_json_dump(smoke, smoke_path)

    profiles = {
        "fast_linear": {
            "model_file": linear_export_path.name,
            "feature_count": linear_feature_count,
            "estimated_multiplicative_depth": 1,
            "candidate_poly_modulus_degree": 8192,
            "candidate_coeff_mod_bit_sizes": [60, 40, 40, 60],
            "candidate_scales": [2**30, 2**40],
            "candidate_packing_batches": [1, 8, 16, 32, 64],
        },
        "accurate_square_mlp": {
            "model_file": square_export_path.name,
            "feature_count": square_feature_count,
            "hidden_width": square_hidden_dim,
            "estimated_multiplicative_depth": 3,
            "candidate_poly_modulus_degree": 16384,
            "candidate_coeff_mod_bit_sizes": [
                60, 40, 40, 40, 60
            ],
            "candidate_scale": 2**40,
            "candidate_packing_batches": [1, 8, 16, 32],
        },
        "decision_variables": [
            "p95_inference_latency",
            "queue_utilization",
            "flow_arrival_rate",
            "memory_utilization",
            "recent_attack_rate",
            "uncertain_prediction_fraction",
        ],
        "invariants": [
            "minimum_128_bit_security_after_library_validation",
            "no_profile_change_mid_batch",
            "no_bootstrapping_in_phase1",
            "fixed_preapproved_key_contexts",
            "bounded_threshold_range",
        ],
    }
    atomic_json_dump(profiles, profile_path)

    gate = {
        "status": (
            "READY_FOR_PHASE_2"
            if (
                linear_export_error < 1e-8
                and square_export_error < 1e-5
            )
            else "CHECK_REQUIRED"
        ),
        "linear_export_max_abs_logit_error": linear_export_error,
        "square_export_max_abs_logit_error": square_export_error,
        "best_linear_model": linear_bundle["test_metrics"],
        "best_square_model_key": square_key,
        "ckks_smoke_test": smoke,
        "next_phase": [
            "Validate every CKKS context at 128-bit security.",
            "Implement fixed encrypted linear inference.",
            "Implement fixed encrypted square-MLP inference.",
            "Benchmark scale, modulus chain, packing, latency, memory, and ciphertext size.",
            "Measure plaintext-versus-encrypted prediction fidelity.",
            "Implement the adaptive controller.",
            "Integrate Ryu, Open vSwitch, and Mininet.",
        ],
    }
    atomic_json_dump(gate, gate_path)

    checkpoints.mark_done(
        SECTION,
        payload,
        required,
        metadata=gate,
    )
    return {
        "status": "completed",
        "phase1_status": gate["status"],
        "phase1_gate": str(gate_path),
    }
