#!/usr/bin/env python3
from __future__ import annotations

# =====================================================================
# Adaptive CKKS InSDN — Phase 2B Targeted Confirmation
# =====================================================================
# Single-file Google Colab runner. No ZIP extraction is required.
#
# Purpose
# -------
# Confirm only the CKKS profiles retained after the Phase 2B quick run:
#
#   • L24 with N=8192, scale 2^35, compact chain [55, 35, 55]
#   • L24 with N=8192, scale 2^40, compact chain [60, 40, 60]
#     as an accuracy/latency comparison
#   • L32 with N=8192, scale 2^40, compact chain [60, 40, 60]
#     for strict and high-recall operation
#   • L32 with N=8192, scale 2^35, compact chain [55, 35, 55]
#     only as a lower-precision high-recall candidate
#
# The script performs:
#
#   1. Exact profile freezing from Phase 1 artifacts
#   2. TenSEAL context validation
#   3. ≥192-sample encrypted fidelity confirmation
#   4. Randomized direct-dot and packed-matrix benchmarks
#   5. Fresh-subprocess peak-RSS measurements
#   6. Confidence intervals, figures, final profile selection, and gate
#   7. Automatic compact evaluation bundle creation
#
# Secret keys remain ephemeral and are never written to Google Drive.
# =====================================================================

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


# =====================================================================
# RUNTIME REPAIR AND DEPENDENCY SETUP
# =====================================================================

def repair_working_directory() -> None:
    """Escape a stale/disconnected Google Drive working directory."""
    fallback = Path("/content") if Path("/content").exists() else Path.home()

    try:
        current = Path.cwd()
    except OSError:
        os.chdir(fallback)
        return

    if str(current).startswith("/content/drive/"):
        os.chdir(fallback)


def ensure_dependencies() -> None:
    required = {
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "matplotlib": "matplotlib",
        "joblib": "joblib",
        "scipy": "scipy",
        "psutil": "psutil",
        "tenseal": "tenseal",
    }

    missing = []
    for import_name, pip_name in required.items():
        try:
            importlib.import_module(import_name)
        except Exception:
            missing.append(pip_name)

    if not missing:
        return

    print("[setup] Installing missing dependencies:")
    for package in missing:
        print("  -", package)

    try:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--disable-pip-version-check",
                *missing,
            ]
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Dependency installation failed. Run this once in Colab and "
            "then rerun the script:\n"
            "  !pip install tenseal psutil scipy matplotlib joblib\n"
            f"Active Python: {sys.version}"
        ) from exc

    # Restart this script so native extensions load in a clean process.
    os.execv(sys.executable, [sys.executable, *sys.argv])


repair_working_directory()
ensure_dependencies()


# =====================================================================
# THIRD-PARTY IMPORTS
# =====================================================================

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
import tenseal as ts

from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


# =====================================================================
# CONFIGURATION
# =====================================================================

@dataclass(frozen=True)
class CKKSContextProfile:
    context_id: str
    poly_modulus_degree: int
    coeff_mod_bit_sizes: tuple[int, ...]
    scale_bits: int
    purpose: str

    @property
    def slot_count(self) -> int:
        return self.poly_modulus_degree // 2

    @property
    def total_modulus_bits(self) -> int:
        return sum(self.coeff_mod_bit_sizes)

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "slot_count": self.slot_count,
            "total_modulus_bits": self.total_modulus_bits,
        }


CONTEXTS = {
    "lin8192_s35_compact": CKKSContextProfile(
        context_id="lin8192_s35_compact",
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=(55, 35, 55),
        scale_bits=35,
        purpose="Reduced-precision compact linear context.",
    ),
    "lin8192_s40_compact": CKKSContextProfile(
        context_id="lin8192_s40_compact",
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=(60, 40, 60),
        scale_bits=40,
        purpose="High-precision compact linear context.",
    ),
}


@dataclass(frozen=True)
class TargetedConfig:
    phase1_root: Path
    output_root: Path
    seed: int = 42
    fidelity_samples: int = 256
    benchmark_repeats: int = 15
    warmup_repeats: int = 3
    batch_sizes: tuple[int, ...] = (8, 32)
    progress_interval: int = 16
    agreement_target: float = 0.999
    max_logit_mae: float = 1e-3
    figure_dpi: int = 1200

    def as_dict(self) -> dict[str, Any]:
        return {
            "phase1_root": str(self.phase1_root),
            "output_root": str(self.output_root),
            "seed": self.seed,
            "fidelity_samples": self.fidelity_samples,
            "benchmark_repeats": self.benchmark_repeats,
            "warmup_repeats": self.warmup_repeats,
            "batch_sizes": list(self.batch_sizes),
            "progress_interval": self.progress_interval,
            "agreement_target": self.agreement_target,
            "max_logit_mae": self.max_logit_mae,
            "figure_dpi": self.figure_dpi,
            "contexts": {
                key: value.as_dict()
                for key, value in CONTEXTS.items()
            },
        }


@dataclass
class FrozenLinearModel:
    model_id: str
    source_model_key: str
    feature_count: int
    feature_names: list[str]
    weights: np.ndarray
    bias: float
    probability_thresholds: dict[str, float]
    logit_thresholds: dict[str, float]
    val_logits: np.ndarray
    test_logits: np.ndarray


@dataclass
class Phase1Data:
    X_val: np.ndarray
    X_test: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    family_test: np.ndarray
    feature_names: list[str]
    L24: FrozenLinearModel
    L32: FrozenLinearModel


# =====================================================================
# FILE, HASH, CHECKPOINT, AND LOG UTILITIES
# =====================================================================

def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            obj,
            handle,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    os.replace(temporary, path)


def build_file_manifest(root: Path, output: Path) -> dict[str, Any]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() != output.resolve():
            files[str(path.relative_to(root))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    payload = {"root": str(root), "files": files}
    atomic_json_dump(payload, output)
    return payload


class CheckpointManager:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        safe = name.replace("/", "__")
        return self.root / f"{safe}.done.json"

    def valid(
        self,
        name: str,
        signature: dict[str, Any],
        outputs: Iterable[Path],
    ) -> bool:
        path = self.path(name)
        if not path.exists():
            return False

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False

        if payload.get("signature_hash") != sha256_json(signature):
            return False

        return all(Path(output).exists() for output in outputs)

    def mark(
        self,
        name: str,
        signature: dict[str, Any],
        outputs: Iterable[Path],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        atomic_json_dump(
            {
                "name": name,
                "completed_at_unix": time.time(),
                "signature_hash": sha256_json(signature),
                "outputs": [str(path) for path in outputs],
                "metadata": metadata or {},
            },
            self.path(name),
        )

    def invalidate_prefix(self, prefix: str) -> None:
        safe = prefix.replace("/", "__")
        for path in self.root.glob(f"{safe}*.done.json"):
            path.unlink()

    def invalidate_all(self) -> None:
        for path in self.root.glob("*.done.json"):
            path.unlink()


class Logger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def info(self, message: str, *args: Any) -> None:
        rendered = message % args if args else message
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"{timestamp} | INFO | {rendered}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def error(self, message: str, *args: Any) -> None:
        rendered = message % args if args else message
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"{timestamp} | ERROR | {rendered}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


# =====================================================================
# METRICS AND THRESHOLDS
# =====================================================================

def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    positive = logits >= 0
    output = np.empty_like(logits)
    output[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_values = np.exp(logits[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def probability_to_logit(probability: float) -> float:
    p = min(max(float(probability), 1e-15), 1.0 - 1e-15)
    return float(np.log(p / (1.0 - p)))


def threshold_max_macro_f1(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    candidates = np.unique(
        np.quantile(
            probabilities,
            np.linspace(0.001, 0.999, 1000),
        )
    )
    best_threshold = 0.5
    best_score = -np.inf

    for threshold in candidates:
        score = f1_score(
            y_true,
            probabilities >= threshold,
            average="macro",
            zero_division=0,
        )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold


def threshold_for_target_fpr(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    target_fpr: float,
) -> float:
    normal_scores = probabilities[y_true == 0]
    if len(normal_scores) == 0:
        return 0.5
    return float(
        np.quantile(normal_scores, 1.0 - target_fpr)
    )


def binary_metrics_from_logits(
    y_true: np.ndarray,
    logits: np.ndarray,
    logit_threshold: float,
) -> dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64)
    probabilities = sigmoid(logits)
    predictions = (logits >= logit_threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_attack": float(
            precision_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "recall_attack": float(
            recall_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def mean_ci95(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    n = len(array)
    mean = float(np.mean(array)) if n else float("nan")
    std = float(np.std(array, ddof=1)) if n > 1 else 0.0
    half = (
        float(
            stats.t.ppf(0.975, df=n - 1)
            * std
            / math.sqrt(n)
        )
        if n > 1
        else 0.0
    )
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


# =====================================================================
# PHASE 1 MODEL LOADING
# =====================================================================

def choose_linear_model(
    sweep: pd.DataFrame,
    registry: dict[str, Any],
    feature_count: int,
) -> tuple[str, Any]:
    candidates = (
        sweep[sweep["feature_count"].eq(feature_count)]
        .sort_values(
            [
                "val_macro_f1",
                "val_fpr",
                "val_pr_auc",
                "seed",
            ],
            ascending=[False, True, False, True],
        )
    )
    row = candidates.iloc[0]
    key = str(row["model_key"])
    return key, registry[key]["model"]


def freeze_linear_model(
    stable_id: str,
    source_model_key: str,
    model: Any,
    feature_count: int,
    feature_names: list[str],
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_val: np.ndarray,
) -> FrozenLinearModel:
    val_logits = model.decision_function(
        X_val[:, :feature_count]
    ).astype(np.float64)

    test_logits = model.decision_function(
        X_test[:, :feature_count]
    ).astype(np.float64)

    val_probabilities = model.predict_proba(
        X_val[:, :feature_count]
    )[:, 1]

    probability_thresholds = {
        "max_macro_f1": threshold_max_macro_f1(
            y_val,
            val_probabilities,
        ),
        "target_fpr_1pct": threshold_for_target_fpr(
            y_val,
            val_probabilities,
            0.01,
        ),
        "target_fpr_2pct": threshold_for_target_fpr(
            y_val,
            val_probabilities,
            0.02,
        ),
    }

    return FrozenLinearModel(
        model_id=stable_id,
        source_model_key=source_model_key,
        feature_count=feature_count,
        feature_names=feature_names[:feature_count],
        weights=model.coef_.reshape(-1).astype(np.float64),
        bias=float(model.intercept_.reshape(-1)[0]),
        probability_thresholds=probability_thresholds,
        logit_thresholds={
            name: probability_to_logit(value)
            for name, value in probability_thresholds.items()
        },
        val_logits=val_logits,
        test_logits=test_logits,
    )


def load_phase1_data(phase1_root: Path) -> Phase1Data:
    arrays = np.load(
        phase1_root / "shared" / "processed_arrays.npz",
        allow_pickle=True,
    )

    X_val = arrays["X_val"]
    X_test = arrays["X_test"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]
    family_test = arrays["family_test"]
    feature_names = arrays[
        "selected_feature_names"
    ].tolist()

    sweep = pd.read_csv(
        phase1_root
        / "04_linear"
        / "linear_feature_sweep.csv"
    )
    registry = joblib.load(
        phase1_root
        / "04_linear"
        / "linear_models.joblib"
    )

    key24, model24 = choose_linear_model(
        sweep,
        registry,
        24,
    )
    key32, model32 = choose_linear_model(
        sweep,
        registry,
        32,
    )

    return Phase1Data(
        X_val=X_val,
        X_test=X_test,
        y_val=y_val,
        y_test=y_test,
        family_test=family_test,
        feature_names=feature_names,
        L24=freeze_linear_model(
            "L24",
            key24,
            model24,
            24,
            feature_names,
            X_val,
            X_test,
            y_val,
        ),
        L32=freeze_linear_model(
            "L32",
            key32,
            model32,
            32,
            feature_names,
            X_val,
            X_test,
            y_val,
        ),
    )


def model_by_id(data: Phase1Data, model_id: str) -> FrozenLinearModel:
    if model_id == "L24":
        return data.L24
    if model_id == "L32":
        return data.L32
    raise ValueError(f"Unknown model_id: {model_id}")


# =====================================================================
# FIDELITY SAMPLE SELECTION
# =====================================================================

def select_fidelity_indices(
    y: np.ndarray,
    logits: np.ndarray,
    thresholds: list[float],
    sample_size: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sample_size = min(sample_size, len(y))

    # Half the sample intentionally concentrates near any operating
    # threshold because numerical flips are most likely there.
    near_count = sample_size // 2
    random_count = sample_size - near_count

    distance = np.min(
        np.stack(
            [
                np.abs(logits - threshold)
                for threshold in thresholds
            ],
            axis=1,
        ),
        axis=1,
    )
    near_indices = np.argsort(distance)[:near_count]

    remaining = np.setdiff1d(
        np.arange(len(y)),
        near_indices,
        assume_unique=False,
    )
    attack_pool = remaining[y[remaining] == 1]
    normal_pool = remaining[y[remaining] == 0]

    attack_count = random_count // 2
    normal_count = random_count - attack_count

    selected_attack = rng.choice(
        attack_pool,
        size=min(attack_count, len(attack_pool)),
        replace=False,
    )
    selected_normal = rng.choice(
        normal_pool,
        size=min(normal_count, len(normal_pool)),
        replace=False,
    )

    selected = np.unique(
        np.concatenate(
            [
                near_indices,
                selected_attack,
                selected_normal,
            ]
        )
    )

    if len(selected) < sample_size:
        extras = np.setdiff1d(
            np.arange(len(y)),
            selected,
        )
        selected = np.concatenate(
            [
                selected,
                rng.choice(
                    extras,
                    size=sample_size - len(selected),
                    replace=False,
                ),
            ]
        )

    return np.sort(selected[:sample_size])


# =====================================================================
# CKKS CONTEXT AND INFERENCE OPERATIONS
# =====================================================================

MAX_TOTAL_MODULUS_BITS_128 = {
    8192: 218,
    16384: 438,
}


def serialize_context_sizes(
    context: Any,
) -> tuple[int | None, int | None]:
    secret_size = None
    public_size = None

    try:
        secret_blob = context.serialize(
            save_public_key=True,
            save_secret_key=True,
            save_galois_keys=True,
            save_relin_keys=True,
        )
        secret_size = len(secret_blob)

        public_context = ts.context_from(secret_blob)
        public_context.make_context_public()
        public_size = len(
            public_context.serialize(
                save_public_key=True,
                save_secret_key=False,
                save_galois_keys=True,
                save_relin_keys=True,
            )
        )
    except Exception:
        try:
            secret_blob = context.serialize()
            secret_size = len(secret_blob)
            public_context = ts.context_from(secret_blob)
            public_context.make_context_public()
            public_size = len(public_context.serialize())
        except Exception:
            pass

    return secret_size, public_size


def create_context(
    profile: CKKSContextProfile,
) -> tuple[Any | None, dict[str, Any]]:
    metadata = {
        **profile.as_dict(),
        "max_total_modulus_bits_128_reference": (
            MAX_TOTAL_MODULUS_BITS_128.get(
                profile.poly_modulus_degree
            )
        ),
        "precheck_total_bits_within_reference": (
            profile.total_modulus_bits
            <= MAX_TOTAL_MODULUS_BITS_128.get(
                profile.poly_modulus_degree,
                0,
            )
        ),
        "accepted_by_tenseal_default_security": False,
    }

    started = time.perf_counter()

    try:
        context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=profile.poly_modulus_degree,
            coeff_mod_bit_sizes=list(
                profile.coeff_mod_bit_sizes
            ),
        )
        context.global_scale = 2 ** profile.scale_bits
        context.generate_galois_keys()

        metadata[
            "context_and_galois_key_seconds"
        ] = time.perf_counter() - started
        metadata[
            "accepted_by_tenseal_default_security"
        ] = True

        secret_size, public_size = serialize_context_sizes(
            context
        )
        metadata["secret_context_bytes"] = secret_size
        metadata[
            "public_evaluation_context_bytes"
        ] = public_size

        return context, metadata

    except Exception as exc:
        metadata[
            "context_and_galois_key_seconds"
        ] = time.perf_counter() - started
        metadata["error"] = repr(exc)
        return None, metadata


def encrypted_linear_direct(
    context: Any,
    x: np.ndarray,
    weights: np.ndarray,
    bias: float,
) -> tuple[Any, Any]:
    encrypted = ts.ckks_vector(
        context,
        np.asarray(x, dtype=np.float64).tolist(),
    )
    result = encrypted.dot(
        np.asarray(weights, dtype=np.float64).tolist()
    )
    result += float(bias)
    return encrypted, result


def build_batch_matrix(
    weights: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    feature_count = len(weights)

    matrix = np.zeros(
        (
            batch_size * feature_count,
            batch_size,
        ),
        dtype=np.float64,
    )

    for batch_index in range(batch_size):
        start = batch_index * feature_count
        matrix[
            start : start + feature_count,
            batch_index,
        ] = weights

    return matrix


def encrypted_linear_packed(
    context: Any,
    X: np.ndarray,
    weights: np.ndarray,
    bias: float,
    matrix: np.ndarray | None = None,
) -> tuple[Any, Any]:
    X = np.asarray(X, dtype=np.float64)
    batch_size = len(X)

    if matrix is None:
        matrix = build_batch_matrix(
            weights,
            batch_size,
        )

    encrypted = ts.ckks_vector(
        context,
        X.reshape(-1).tolist(),
    )
    result = encrypted.matmul(matrix.tolist())
    result += [float(bias)] * batch_size

    return encrypted, result


# =====================================================================
# PEAK-RSS MONITOR
# =====================================================================

class PeakRSSMonitor:
    def __init__(self, interval_seconds: float = 0.005):
        self.interval_seconds = interval_seconds
        self.process = psutil.Process()
        self.start_rss = 0
        self.peak_rss = 0
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            rss = self.process.memory_info().rss
            self.peak_rss = max(self.peak_rss, rss)
            time.sleep(self.interval_seconds)

    def __enter__(self):
        self.start_rss = self.process.memory_info().rss
        self.peak_rss = self.start_rss
        self.thread = threading.Thread(
            target=self._sample,
            daemon=True,
        )
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)

    @property
    def peak_delta_bytes(self) -> int:
        return max(0, self.peak_rss - self.start_rss)


# =====================================================================
# TARGETED EXPERIMENT DEFINITIONS
# =====================================================================

FIDELITY_COMBINATIONS = (
    ("L24", "lin8192_s35_compact"),
    ("L24", "lin8192_s40_compact"),
    ("L32", "lin8192_s35_compact"),
    ("L32", "lin8192_s40_compact"),
)


def benchmark_combinations(
    batch_sizes: tuple[int, ...],
) -> list[dict[str, Any]]:
    combinations: list[dict[str, Any]] = []

    for model_id, context_id in FIDELITY_COMBINATIONS:
        combinations.append(
            {
                "model_id": model_id,
                "context_id": context_id,
                "kernel": "direct_dot",
                "batch_size": 1,
            }
        )

        for batch_size in batch_sizes:
            combinations.append(
                {
                    "model_id": model_id,
                    "context_id": context_id,
                    "kernel": "packed_matmul",
                    "batch_size": batch_size,
                }
            )

    return combinations


# =====================================================================
# STAGE 1 — PROFILE FREEZE
# =====================================================================

def run_profile_freeze(
    config: TargetedConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    output = config.output_root / "01_profiles"
    output.mkdir(parents=True, exist_ok=True)

    profiles_path = output / "frozen_profiles.json"
    samples_path = output / "fidelity_sample_indices.npz"
    plaintext_path = output / "plaintext_metrics.json"

    sources = [
        config.phase1_root
        / "shared"
        / "processed_arrays.npz",
        config.phase1_root
        / "04_linear"
        / "linear_feature_sweep.csv",
        config.phase1_root
        / "04_linear"
        / "linear_models.joblib",
        config.phase1_root
        / "Phase2_CKKS"
        / "phase2a_gate.json",
    ]

    signature = {
        **config.as_dict(),
        "source_hashes": {
            str(path.relative_to(config.phase1_root)): (
                sha256_file(path)
            )
            for path in sources
        },
    }

    required = [
        profiles_path,
        samples_path,
        plaintext_path,
    ]

    if checkpoints.valid(
        "profile_freeze",
        signature,
        required,
    ):
        logger.info(
            "Profile freeze checkpoint valid; skipping."
        )
        return {
            "status": "skipped",
            "profiles": str(profiles_path),
        }

    phase2a_gate = json.loads(
        (
            config.phase1_root
            / "Phase2_CKKS"
            / "phase2a_gate.json"
        ).read_text(encoding="utf-8")
    )

    if phase2a_gate.get("status") != "READY_FOR_PHASE2B":
        raise RuntimeError(
            "Phase 2A gate is not READY_FOR_PHASE2B."
        )

    data = load_phase1_data(config.phase1_root)

    profiles_payload = {
        "phase2a_status": phase2a_gate["status"],
        "models": {
            "L24": {
                "source_model_key": (
                    data.L24.source_model_key
                ),
                "feature_count": data.L24.feature_count,
                "feature_names": data.L24.feature_names,
                "probability_thresholds": (
                    data.L24.probability_thresholds
                ),
                "logit_thresholds": (
                    data.L24.logit_thresholds
                ),
            },
            "L32": {
                "source_model_key": (
                    data.L32.source_model_key
                ),
                "feature_count": data.L32.feature_count,
                "feature_names": data.L32.feature_names,
                "probability_thresholds": (
                    data.L32.probability_thresholds
                ),
                "logit_thresholds": (
                    data.L32.logit_thresholds
                ),
            },
        },
        "candidate_contexts": {
            key: value.as_dict()
            for key, value in CONTEXTS.items()
        },
        "operational_profiles_to_confirm": {
            "L24_BALANCED": {
                "model_id": "L24",
                "threshold_policy": "target_fpr_2pct",
                "primary_context": (
                    "lin8192_s35_compact"
                ),
                "comparison_context": (
                    "lin8192_s40_compact"
                ),
            },
            "L32_STRICT": {
                "model_id": "L32",
                "threshold_policy": "target_fpr_1pct",
                "required_context": (
                    "lin8192_s40_compact"
                ),
            },
            "L32_HIGH_RECALL": {
                "model_id": "L32",
                "threshold_policy": "target_fpr_2pct",
                "primary_context": (
                    "lin8192_s40_compact"
                ),
                "lower_precision_candidate": (
                    "lin8192_s35_compact"
                ),
            },
        },
    }

    atomic_json_dump(
        profiles_payload,
        profiles_path,
    )

    plaintext_payload = {}
    for model in (data.L24, data.L32):
        plaintext_payload[model.model_id] = {}
        for policy, threshold in (
            model.logit_thresholds.items()
        ):
            plaintext_payload[
                model.model_id
            ][policy] = binary_metrics_from_logits(
                data.y_test,
                model.test_logits,
                threshold,
            )

    atomic_json_dump(
        plaintext_payload,
        plaintext_path,
    )

    L24_indices = select_fidelity_indices(
        data.y_test,
        data.L24.test_logits,
        list(data.L24.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed,
    )
    L32_indices = select_fidelity_indices(
        data.y_test,
        data.L32.test_logits,
        list(data.L32.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed + 1,
    )

    np.savez_compressed(
        samples_path,
        L24_indices=L24_indices,
        L32_indices=L32_indices,
    )

    checkpoints.mark(
        "profile_freeze",
        signature,
        required,
        metadata={
            "L24_model_key": (
                data.L24.source_model_key
            ),
            "L32_model_key": (
                data.L32.source_model_key
            ),
            "fidelity_samples": (
                config.fidelity_samples
            ),
        },
    )

    return {
        "status": "completed",
        "profiles": str(profiles_path),
        "samples": str(samples_path),
    }


# =====================================================================
# STAGE 2 — CONTEXT VALIDATION
# =====================================================================

def run_context_validation(
    config: TargetedConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    output = config.output_root / "02_context_validation"
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "context_validation.csv"

    signature = {
        **config.as_dict(),
        "processed_arrays_sha256": sha256_file(
            config.phase1_root
            / "shared"
            / "processed_arrays.npz"
        ),
    }

    if checkpoints.valid(
        "context_validation",
        signature,
        [result_path],
    ):
        logger.info(
            "Context validation checkpoint valid; skipping."
        )
        return {
            "status": "skipped",
            "results": str(result_path),
        }

    data = load_phase1_data(config.phase1_root)
    rows = []

    for context_id, profile in CONTEXTS.items():
        logger.info(
            "Validating context %s",
            context_id,
        )

        context, metadata = create_context(profile)
        row = dict(metadata)

        if context is None:
            row["smoke_success"] = False
            rows.append(row)
            continue

        try:
            started = time.perf_counter()
            encrypted, result = encrypted_linear_direct(
                context,
                data.X_test[
                    0,
                    : data.L32.feature_count,
                ],
                data.L32.weights,
                data.L32.bias,
            )
            elapsed = time.perf_counter() - started
            decrypted = float(result.decrypt()[0])
            expected = float(data.L32.test_logits[0])

            row.update(
                {
                    "smoke_success": True,
                    "smoke_seconds": elapsed,
                    "smoke_plain_logit": expected,
                    "smoke_decrypted_logit": decrypted,
                    "smoke_abs_error": abs(
                        decrypted - expected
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

        rows.append(row)

    pd.DataFrame(rows).to_csv(
        result_path,
        index=False,
    )

    checkpoints.mark(
        "context_validation",
        signature,
        [result_path],
        metadata={
            "contexts": len(rows),
            "successful": sum(
                bool(row.get("smoke_success"))
                for row in rows
            ),
        },
    )

    return {
        "status": "completed",
        "results": str(result_path),
    }


# =====================================================================
# STAGE 3 — TARGETED ENCRYPTED FIDELITY
# =====================================================================

def run_one_fidelity_combination(
    config: TargetedConfig,
    data: Phase1Data,
    model: FrozenLinearModel,
    context_profile: CKKSContextProfile,
    indices: np.ndarray,
    result_path: Path,
    logger: Logger,
) -> None:
    context, metadata = create_context(context_profile)

    if context is None:
        pd.DataFrame(
            [
                {
                    "success": False,
                    "model_id": model.model_id,
                    "context_id": (
                        context_profile.context_id
                    ),
                    "error": metadata.get("error"),
                }
            ]
        ).to_csv(result_path, index=False)
        return

    rows = []

    for position, index in enumerate(indices):
        x = data.X_test[
            index,
            : model.feature_count,
        ]

        started = time.perf_counter()
        encrypted, result = encrypted_linear_direct(
            context,
            x,
            model.weights,
            model.bias,
        )
        encrypt_evaluate_seconds = (
            time.perf_counter() - started
        )

        decrypt_started = time.perf_counter()
        decrypted = float(result.decrypt()[0])
        decrypt_seconds = (
            time.perf_counter() - decrypt_started
        )

        plain = float(model.test_logits[index])

        row = {
            "success": True,
            "model_id": model.model_id,
            "context_id": context_profile.context_id,
            "sample_position": position,
            "test_index": int(index),
            "true_label": int(data.y_test[index]),
            "attack_family": str(
                data.family_test[index]
            ),
            "plain_logit": plain,
            "encrypted_logit": decrypted,
            "signed_error": decrypted - plain,
            "abs_error": abs(decrypted - plain),
            "encrypt_evaluate_seconds": (
                encrypt_evaluate_seconds
            ),
            "decrypt_seconds": decrypt_seconds,
            "total_seconds": (
                encrypt_evaluate_seconds
                + decrypt_seconds
            ),
            "input_ciphertext_bytes": len(
                encrypted.serialize()
            ),
            "output_ciphertext_bytes": len(
                result.serialize()
            ),
        }

        for policy, threshold in (
            model.logit_thresholds.items()
        ):
            plain_prediction = int(
                plain >= threshold
            )
            encrypted_prediction = int(
                decrypted >= threshold
            )

            row[
                f"plain_pred__{policy}"
            ] = plain_prediction
            row[
                f"encrypted_pred__{policy}"
            ] = encrypted_prediction
            row[
                f"flip__{policy}"
            ] = int(
                plain_prediction
                != encrypted_prediction
            )
            row[
                f"fp_flip__{policy}"
            ] = int(
                plain_prediction == 0
                and encrypted_prediction == 1
                and data.y_test[index] == 0
            )
            row[
                f"fn_flip__{policy}"
            ] = int(
                plain_prediction == 1
                and encrypted_prediction == 0
                and data.y_test[index] == 1
            )

        rows.append(row)

        if (
            (position + 1)
            % config.progress_interval
            == 0
            or position + 1 == len(indices)
        ):
            logger.info(
                "%s / %s: %d/%d encrypted samples",
                model.model_id,
                context_profile.context_id,
                position + 1,
                len(indices),
            )

    pd.DataFrame(rows).to_csv(
        result_path,
        index=False,
    )


def run_fidelity(
    config: TargetedConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    output = config.output_root / "03_fidelity"
    output.mkdir(parents=True, exist_ok=True)

    data = load_phase1_data(config.phase1_root)
    samples = np.load(
        config.output_root
        / "01_profiles"
        / "fidelity_sample_indices.npz"
    )

    generated = []

    for model_id, context_id in (
        FIDELITY_COMBINATIONS
    ):
        model = model_by_id(data, model_id)
        context_profile = CONTEXTS[context_id]
        indices = samples[f"{model_id}_indices"]

        checkpoint_name = (
            f"fidelity__{model_id}__{context_id}"
        )
        result_path = output / (
            f"{model_id}__{context_id}.csv"
        )

        signature = {
            **config.as_dict(),
            "model_id": model_id,
            "source_model_key": (
                model.source_model_key
            ),
            "context": context_profile.as_dict(),
            "processed_arrays_sha256": sha256_file(
                config.phase1_root
                / "shared"
                / "processed_arrays.npz"
            ),
        }

        if checkpoints.valid(
            checkpoint_name,
            signature,
            [result_path],
        ):
            logger.info(
                "%s checkpoint valid; skipping.",
                checkpoint_name,
            )
        else:
            logger.info(
                "Starting %s",
                checkpoint_name,
            )

            run_one_fidelity_combination(
                config,
                data,
                model,
                context_profile,
                indices,
                result_path,
                logger,
            )

            checkpoints.mark(
                checkpoint_name,
                signature,
                [result_path],
            )

        generated.append(result_path)

    combined = pd.concat(
        [
            pd.read_csv(path)
            for path in generated
        ],
        ignore_index=True,
    )

    combined_path = output / "fidelity_all.csv"
    combined.to_csv(
        combined_path,
        index=False,
    )

    return {
        "status": "completed",
        "combined": str(combined_path),
        "combinations": len(generated),
    }


# =====================================================================
# STAGE 4 — RANDOMIZED PERFORMANCE BENCHMARKS
# =====================================================================

def benchmark_direct_combination(
    config: TargetedConfig,
    data: Phase1Data,
    model: FrozenLinearModel,
    context_profile: CKKSContextProfile,
    rng: np.random.Generator,
) -> pd.DataFrame:
    context, metadata = create_context(context_profile)

    if context is None:
        return pd.DataFrame(
            [
                {
                    "success": False,
                    "model_id": model.model_id,
                    "context_id": (
                        context_profile.context_id
                    ),
                    "kernel": "direct_dot",
                    "batch_size": 1,
                    "error": metadata.get("error"),
                }
            ]
        )

    # Warm-up is excluded from timings.
    for _ in range(config.warmup_repeats):
        index = int(rng.integers(len(data.X_test)))
        _, result = encrypted_linear_direct(
            context,
            data.X_test[
                index,
                : model.feature_count,
            ],
            model.weights,
            model.bias,
        )
        result.decrypt()

    rows = []
    repeat_order = list(
        range(config.benchmark_repeats)
    )
    rng.shuffle(repeat_order)

    for execution_order, repeat_id in enumerate(
        repeat_order
    ):
        index = int(rng.integers(len(data.X_test)))
        x = data.X_test[
            index,
            : model.feature_count,
        ]
        expected = float(model.test_logits[index])

        started = time.perf_counter()
        encrypted, result = encrypted_linear_direct(
            context,
            x,
            model.weights,
            model.bias,
        )
        encrypt_evaluate_seconds = (
            time.perf_counter() - started
        )

        decrypt_started = time.perf_counter()
        decrypted = float(result.decrypt()[0])
        decrypt_seconds = (
            time.perf_counter() - decrypt_started
        )

        total_seconds = (
            encrypt_evaluate_seconds
            + decrypt_seconds
        )

        rows.append(
            {
                "success": True,
                "model_id": model.model_id,
                "context_id": (
                    context_profile.context_id
                ),
                "kernel": "direct_dot",
                "batch_size": 1,
                "repeat_id": repeat_id,
                "execution_order": execution_order,
                "test_index": index,
                "encrypt_evaluate_seconds": (
                    encrypt_evaluate_seconds
                ),
                "decrypt_seconds": decrypt_seconds,
                "total_seconds": total_seconds,
                "throughput_flows_per_second": (
                    1.0 / max(total_seconds, 1e-15)
                ),
                "plain_logit": expected,
                "encrypted_logit": decrypted,
                "abs_error": abs(
                    decrypted - expected
                ),
                "input_ciphertext_bytes": len(
                    encrypted.serialize()
                ),
                "output_ciphertext_bytes": len(
                    result.serialize()
                ),
                "input_bytes_per_flow": len(
                    encrypted.serialize()
                ),
                "output_bytes_per_flow": len(
                    result.serialize()
                ),
            }
        )

    return pd.DataFrame(rows)


def benchmark_packed_combination(
    config: TargetedConfig,
    data: Phase1Data,
    model: FrozenLinearModel,
    context_profile: CKKSContextProfile,
    batch_size: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if (
        batch_size * model.feature_count
        > context_profile.slot_count
    ):
        return pd.DataFrame(
            [
                {
                    "success": False,
                    "model_id": model.model_id,
                    "context_id": (
                        context_profile.context_id
                    ),
                    "kernel": "packed_matmul",
                    "batch_size": batch_size,
                    "error": "slot_capacity_exceeded",
                }
            ]
        )

    context, metadata = create_context(context_profile)

    if context is None:
        return pd.DataFrame(
            [
                {
                    "success": False,
                    "model_id": model.model_id,
                    "context_id": (
                        context_profile.context_id
                    ),
                    "kernel": "packed_matmul",
                    "batch_size": batch_size,
                    "error": metadata.get("error"),
                }
            ]
        )

    matrix = build_batch_matrix(
        model.weights,
        batch_size,
    )

    for _ in range(config.warmup_repeats):
        indices = rng.choice(
            len(data.X_test),
            size=batch_size,
            replace=False,
        )
        _, result = encrypted_linear_packed(
            context,
            data.X_test[
                indices,
                : model.feature_count,
            ],
            model.weights,
            model.bias,
            matrix=matrix,
        )
        result.decrypt()

    rows = []
    repeat_order = list(
        range(config.benchmark_repeats)
    )
    rng.shuffle(repeat_order)

    for execution_order, repeat_id in enumerate(
        repeat_order
    ):
        indices = rng.choice(
            len(data.X_test),
            size=batch_size,
            replace=False,
        )

        X_batch = data.X_test[
            indices,
            : model.feature_count,
        ]
        expected = (
            X_batch.astype(np.float64)
            @ model.weights
            + model.bias
        )

        started = time.perf_counter()
        encrypted, result = encrypted_linear_packed(
            context,
            X_batch,
            model.weights,
            model.bias,
            matrix=matrix,
        )
        encrypt_evaluate_seconds = (
            time.perf_counter() - started
        )

        decrypt_started = time.perf_counter()
        decrypted = np.asarray(
            result.decrypt()[:batch_size],
            dtype=np.float64,
        )
        decrypt_seconds = (
            time.perf_counter() - decrypt_started
        )

        total_seconds = (
            encrypt_evaluate_seconds
            + decrypt_seconds
        )
        error = decrypted - expected

        input_bytes = len(encrypted.serialize())
        output_bytes = len(result.serialize())

        rows.append(
            {
                "success": True,
                "model_id": model.model_id,
                "context_id": (
                    context_profile.context_id
                ),
                "kernel": "packed_matmul",
                "batch_size": batch_size,
                "repeat_id": repeat_id,
                "execution_order": execution_order,
                "encrypt_evaluate_seconds": (
                    encrypt_evaluate_seconds
                ),
                "decrypt_seconds": decrypt_seconds,
                "total_seconds": total_seconds,
                "throughput_flows_per_second": (
                    batch_size
                    / max(total_seconds, 1e-15)
                ),
                "logit_mae": float(
                    np.mean(np.abs(error))
                ),
                "logit_rmse": float(
                    np.sqrt(np.mean(error ** 2))
                ),
                "logit_max_abs_error": float(
                    np.max(np.abs(error))
                ),
                "input_ciphertext_bytes": input_bytes,
                "output_ciphertext_bytes": output_bytes,
                "input_bytes_per_flow": (
                    input_bytes / batch_size
                ),
                "output_bytes_per_flow": (
                    output_bytes / batch_size
                ),
            }
        )

    return pd.DataFrame(rows)


def run_performance(
    config: TargetedConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    output = config.output_root / "04_performance"
    output.mkdir(parents=True, exist_ok=True)

    data = load_phase1_data(config.phase1_root)
    combinations = benchmark_combinations(
        config.batch_sizes
    )

    # Randomize model/context/kernel execution order to reduce
    # temperature and temporal ordering bias.
    randomizer = random.Random(config.seed + 100)
    randomizer.shuffle(combinations)

    generated = []

    for combination_order, combination in enumerate(
        combinations
    ):
        model_id = combination["model_id"]
        context_id = combination["context_id"]
        kernel = combination["kernel"]
        batch_size = int(
            combination["batch_size"]
        )

        model = model_by_id(data, model_id)
        context_profile = CONTEXTS[context_id]

        checkpoint_name = (
            f"performance__{model_id}__"
            f"{context_id}__{kernel}__b{batch_size}"
        )
        result_path = output / (
            f"{model_id}__{context_id}__"
            f"{kernel}__batch{batch_size}.csv"
        )

        signature = {
            **config.as_dict(),
            "combination": combination,
            "combination_order": combination_order,
            "source_model_key": (
                model.source_model_key
            ),
            "processed_arrays_sha256": sha256_file(
                config.phase1_root
                / "shared"
                / "processed_arrays.npz"
            ),
        }

        if checkpoints.valid(
            checkpoint_name,
            signature,
            [result_path],
        ):
            logger.info(
                "%s checkpoint valid; skipping.",
                checkpoint_name,
            )
        else:
            logger.info(
                "Starting %s (%d/%d)",
                checkpoint_name,
                combination_order + 1,
                len(combinations),
            )

            rng = np.random.default_rng(
                config.seed
                + 1000
                + combination_order
            )

            if kernel == "direct_dot":
                frame = benchmark_direct_combination(
                    config,
                    data,
                    model,
                    context_profile,
                    rng,
                )
            else:
                frame = benchmark_packed_combination(
                    config,
                    data,
                    model,
                    context_profile,
                    batch_size,
                    rng,
                )

            frame[
                "combination_execution_order"
            ] = combination_order
            frame.to_csv(
                result_path,
                index=False,
            )

            checkpoints.mark(
                checkpoint_name,
                signature,
                [result_path],
            )

        generated.append(result_path)

    combined = pd.concat(
        [
            pd.read_csv(path)
            for path in generated
        ],
        ignore_index=True,
    )

    combined_path = output / "performance_all.csv"
    combined.to_csv(
        combined_path,
        index=False,
    )

    return {
        "status": "completed",
        "combined": str(combined_path),
        "combinations": len(generated),
    }


# =====================================================================
# STAGE 5 — FRESH-SUBPROCESS MEMORY MEASUREMENT
# =====================================================================

def memory_worker(
    spec_path: Path,
    output_path: Path,
) -> None:
    spec = json.loads(
        spec_path.read_text(encoding="utf-8")
    )

    phase1_root = Path(spec["phase1_root"])
    model_id = spec["model_id"]
    context_id = spec["context_id"]
    kernel = spec["kernel"]
    batch_size = int(spec["batch_size"])
    seed = int(spec["seed"])

    process = psutil.Process()
    rss_before_data = process.memory_info().rss

    data = load_phase1_data(phase1_root)
    model = model_by_id(data, model_id)
    rss_after_data = process.memory_info().rss

    context_profile = CONTEXTS[context_id]
    context, metadata = create_context(context_profile)

    if context is None:
        atomic_json_dump(
            {
                "success": False,
                "model_id": model_id,
                "context_id": context_id,
                "kernel": kernel,
                "batch_size": batch_size,
                "error": metadata.get("error"),
            },
            output_path,
        )
        return

    rss_after_context = process.memory_info().rss
    rng = np.random.default_rng(seed)

    if kernel == "direct_dot":
        index = int(rng.integers(len(data.X_test)))
        x = data.X_test[
            index,
            : model.feature_count,
        ]

        # One warm-up outside the monitor.
        _, warm_result = encrypted_linear_direct(
            context,
            x,
            model.weights,
            model.bias,
        )
        warm_result.decrypt()

        with PeakRSSMonitor() as monitor:
            encrypted, result = encrypted_linear_direct(
                context,
                x,
                model.weights,
                model.bias,
            )
            result.decrypt()

    else:
        indices = rng.choice(
            len(data.X_test),
            size=batch_size,
            replace=False,
        )
        X_batch = data.X_test[
            indices,
            : model.feature_count,
        ]
        matrix = build_batch_matrix(
            model.weights,
            batch_size,
        )

        _, warm_result = encrypted_linear_packed(
            context,
            X_batch,
            model.weights,
            model.bias,
            matrix=matrix,
        )
        warm_result.decrypt()

        with PeakRSSMonitor() as monitor:
            encrypted, result = encrypted_linear_packed(
                context,
                X_batch,
                model.weights,
                model.bias,
                matrix=matrix,
            )
            result.decrypt()

    atomic_json_dump(
        {
            "success": True,
            "model_id": model_id,
            "context_id": context_id,
            "kernel": kernel,
            "batch_size": batch_size,
            "rss_before_data_bytes": rss_before_data,
            "rss_after_data_bytes": rss_after_data,
            "rss_after_context_bytes": (
                rss_after_context
            ),
            "peak_operation_rss_bytes": (
                monitor.peak_rss
            ),
            "operation_peak_delta_from_context_bytes": (
                max(
                    0,
                    monitor.peak_rss
                    - rss_after_context,
                )
            ),
            "full_process_peak_increment_bytes": (
                max(
                    0,
                    monitor.peak_rss
                    - rss_before_data,
                )
            ),
            "input_ciphertext_bytes": len(
                encrypted.serialize()
            ),
            "output_ciphertext_bytes": len(
                result.serialize()
            ),
            "context_metadata": metadata,
        },
        output_path,
    )


def run_memory_measurements(
    config: TargetedConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
    script_file: Path,
) -> dict[str, Any]:
    output = config.output_root / "05_memory"
    specs_dir = output / "worker_specs"
    worker_dir = output / "worker_results"

    for directory in (
        output,
        specs_dir,
        worker_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    combinations = benchmark_combinations(
        config.batch_sizes
    )
    generated = []

    for order, combination in enumerate(combinations):
        model_id = combination["model_id"]
        context_id = combination["context_id"]
        kernel = combination["kernel"]
        batch_size = int(
            combination["batch_size"]
        )

        checkpoint_name = (
            f"memory__{model_id}__{context_id}"
            f"__{kernel}__b{batch_size}"
        )
        result_path = worker_dir / (
            f"{model_id}__{context_id}__"
            f"{kernel}__batch{batch_size}.json"
        )
        spec_path = specs_dir / (
            f"{model_id}__{context_id}__"
            f"{kernel}__batch{batch_size}.json"
        )

        spec = {
            "phase1_root": str(
                config.phase1_root
            ),
            "model_id": model_id,
            "context_id": context_id,
            "kernel": kernel,
            "batch_size": batch_size,
            "seed": config.seed + 5000 + order,
        }
        atomic_json_dump(spec, spec_path)

        signature = {
            **config.as_dict(),
            "worker_spec": spec,
            "script_sha256": sha256_file(
                script_file
            ),
        }

        if checkpoints.valid(
            checkpoint_name,
            signature,
            [result_path],
        ):
            logger.info(
                "%s checkpoint valid; skipping.",
                checkpoint_name,
            )
        else:
            logger.info(
                "Starting fresh-process %s (%d/%d)",
                checkpoint_name,
                order + 1,
                len(combinations),
            )

            command = [
                sys.executable,
                str(script_file),
                "--memory-worker-spec",
                str(spec_path),
                "--memory-worker-output",
                str(result_path),
            ]

            completed = subprocess.run(
                command,
                text=True,
                capture_output=True,
            )

            if completed.returncode != 0:
                atomic_json_dump(
                    {
                        "success": False,
                        "model_id": model_id,
                        "context_id": context_id,
                        "kernel": kernel,
                        "batch_size": batch_size,
                        "returncode": (
                            completed.returncode
                        ),
                        "stdout": completed.stdout,
                        "stderr": completed.stderr,
                    },
                    result_path,
                )

            checkpoints.mark(
                checkpoint_name,
                signature,
                [result_path],
            )

        generated.append(result_path)

    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in generated
    ]
    combined_path = output / "memory_all.csv"
    pd.json_normalize(rows).to_csv(
        combined_path,
        index=False,
    )

    return {
        "status": "completed",
        "combined": str(combined_path),
        "combinations": len(generated),
    }


# =====================================================================
# STAGE 6 — REPORT, FINAL PROFILE SELECTION, AND GATE
# =====================================================================

def summarize_fidelity(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    successes = raw[raw["success"].eq(True)]
    rows = []

    for (model_id, context_id), group in (
        successes.groupby(
            ["model_id", "context_id"]
        )
    ):
        errors = (
            group["encrypted_logit"]
            - group["plain_logit"]
        ).to_numpy(dtype=np.float64)

        row = {
            "model_id": model_id,
            "context_id": context_id,
            "samples": len(group),
            "logit_mae": float(
                np.mean(np.abs(errors))
            ),
            "logit_rmse": float(
                np.sqrt(np.mean(errors ** 2))
            ),
            "logit_max_abs_error": float(
                np.max(np.abs(errors))
            ),
            "logit_mean_signed_error": float(
                np.mean(errors)
            ),
            "logit_std_error": float(
                np.std(errors, ddof=1)
            )
            if len(errors) > 1
            else 0.0,
            "mean_total_seconds": float(
                group["total_seconds"].mean()
            ),
            "p95_total_seconds": float(
                group["total_seconds"].quantile(
                    0.95
                )
            ),
            "mean_input_ciphertext_bytes": float(
                group[
                    "input_ciphertext_bytes"
                ].mean()
            ),
            "mean_output_ciphertext_bytes": float(
                group[
                    "output_ciphertext_bytes"
                ].mean()
            ),
        }

        for policy in (
            "max_macro_f1",
            "target_fpr_1pct",
            "target_fpr_2pct",
        ):
            flip_column = f"flip__{policy}"

            if flip_column not in group.columns:
                continue

            row[
                f"agreement__{policy}"
            ] = float(
                1.0 - group[flip_column].mean()
            )
            row[
                f"flips__{policy}"
            ] = int(group[flip_column].sum())
            row[
                f"fp_flips__{policy}"
            ] = int(
                group[
                    f"fp_flip__{policy}"
                ].sum()
            )
            row[
                f"fn_flips__{policy}"
            ] = int(
                group[
                    f"fn_flip__{policy}"
                ].sum()
            )

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_performance(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    successes = raw[raw["success"].eq(True)]
    rows = []

    group_columns = [
        "model_id",
        "context_id",
        "kernel",
        "batch_size",
    ]

    for keys, group in successes.groupby(
        group_columns
    ):
        model_id, context_id, kernel, batch_size = keys

        row = {
            "model_id": model_id,
            "context_id": context_id,
            "kernel": kernel,
            "batch_size": int(batch_size),
            "repeats": len(group),
            "mean_input_bytes_per_flow": float(
                group[
                    "input_bytes_per_flow"
                ].mean()
            ),
            "mean_output_bytes_per_flow": float(
                group[
                    "output_bytes_per_flow"
                ].mean()
            ),
            "mean_total_bytes_per_flow": float(
                (
                    group[
                        "input_bytes_per_flow"
                    ]
                    + group[
                        "output_bytes_per_flow"
                    ]
                ).mean()
            ),
            "mean_abs_error": float(
                group.get(
                    "abs_error",
                    group.get(
                        "logit_mae",
                        pd.Series(
                            [np.nan] * len(group)
                        ),
                    ),
                ).mean()
            ),
        }

        for metric in (
            "encrypt_evaluate_seconds",
            "decrypt_seconds",
            "total_seconds",
            "throughput_flows_per_second",
        ):
            statistics = mean_ci95(
                group[metric]
            )
            for name, value in statistics.items():
                row[
                    f"{metric}_{name}"
                ] = value

        rows.append(row)

    return pd.DataFrame(rows)


def acceptance_rows(
    fidelity: pd.DataFrame,
    config: TargetedConfig,
) -> pd.DataFrame:
    rows = []

    requirements = [
        {
            "profile": "L24_BALANCED",
            "model_id": "L24",
            "context_id": "lin8192_s35_compact",
            "policy": "target_fpr_2pct",
            "required": True,
        },
        {
            "profile": "L24_BALANCED_S40_COMPARISON",
            "model_id": "L24",
            "context_id": "lin8192_s40_compact",
            "policy": "target_fpr_2pct",
            "required": False,
        },
        {
            "profile": "L32_STRICT",
            "model_id": "L32",
            "context_id": "lin8192_s40_compact",
            "policy": "target_fpr_1pct",
            "required": True,
        },
        {
            "profile": "L32_HIGH_RECALL",
            "model_id": "L32",
            "context_id": "lin8192_s40_compact",
            "policy": "target_fpr_2pct",
            "required": True,
        },
        {
            "profile": "L32_HIGH_RECALL_S35_CANDIDATE",
            "model_id": "L32",
            "context_id": "lin8192_s35_compact",
            "policy": "target_fpr_2pct",
            "required": False,
        },
        {
            "profile": "L32_STRICT_S35_NEGATIVE_CONTROL",
            "model_id": "L32",
            "context_id": "lin8192_s35_compact",
            "policy": "target_fpr_1pct",
            "required": False,
        },
    ]

    for requirement in requirements:
        subset = fidelity[
            fidelity["model_id"].eq(
                requirement["model_id"]
            )
            & fidelity["context_id"].eq(
                requirement["context_id"]
            )
        ]

        if subset.empty:
            agreement = 0.0
            logit_mae = float("inf")
        else:
            row = subset.iloc[0]
            agreement = float(
                row.get(
                    "agreement__"
                    + requirement["policy"],
                    0.0,
                )
            )
            logit_mae = float(
                row["logit_mae"]
            )

        accepted = bool(
            agreement
            >= config.agreement_target
            and logit_mae
            <= config.max_logit_mae
        )

        rows.append(
            {
                **requirement,
                "prediction_agreement": agreement,
                "logit_mae": logit_mae,
                "agreement_target": (
                    config.agreement_target
                ),
                "max_logit_mae_target": (
                    config.max_logit_mae
                ),
                "accepted": accepted,
            }
        )

    return pd.DataFrame(rows)


def choose_final_profiles(
    acceptance: pd.DataFrame,
    performance: pd.DataFrame,
    memory: pd.DataFrame,
) -> dict[str, Any]:
    def accepted(profile: str) -> bool:
        subset = acceptance[
            acceptance["profile"].eq(profile)
        ]
        return (
            not subset.empty
            and bool(subset.iloc[0]["accepted"])
        )

    L24_context = (
        "lin8192_s35_compact"
        if accepted("L24_BALANCED")
        else "lin8192_s40_compact"
    )

    L32_high_recall_context = (
        "lin8192_s35_compact"
        if accepted(
            "L32_HIGH_RECALL_S35_CANDIDATE"
        )
        else "lin8192_s40_compact"
    )

    def mode_record(
        model_id: str,
        context_id: str,
        kernel: str,
        batch_size: int,
    ) -> dict[str, Any] | None:
        subset = performance[
            performance["model_id"].eq(
                model_id
            )
            & performance["context_id"].eq(
                context_id
            )
            & performance["kernel"].eq(
                kernel
            )
            & performance["batch_size"].eq(
                batch_size
            )
        ]

        if subset.empty:
            return None

        record = subset.iloc[0].to_dict()

        memory_subset = memory[
            memory["model_id"].eq(model_id)
            & memory["context_id"].eq(
                context_id
            )
            & memory["kernel"].eq(kernel)
            & memory["batch_size"].eq(
                batch_size
            )
        ]

        if not memory_subset.empty:
            memory_row = memory_subset.iloc[0]
            record[
                "operation_peak_delta_from_context_bytes"
            ] = memory_row.get(
                "operation_peak_delta_from_context_bytes"
            )
            record[
                "full_process_peak_increment_bytes"
            ] = memory_row.get(
                "full_process_peak_increment_bytes"
            )

        return record

    return {
        "L24_BALANCED": {
            "model_id": "L24",
            "context_id": L24_context,
            "threshold_policy": (
                "target_fpr_2pct"
            ),
            "default_kernel": mode_record(
                "L24",
                L24_context,
                "direct_dot",
                1,
            ),
            "moderate_queue_kernel": mode_record(
                "L24",
                L24_context,
                "packed_matmul",
                8,
            ),
            "communication_saver_kernel": (
                mode_record(
                    "L24",
                    L24_context,
                    "packed_matmul",
                    32,
                )
            ),
        },
        "L32_STRICT": {
            "model_id": "L32",
            "context_id": (
                "lin8192_s40_compact"
            ),
            "threshold_policy": (
                "target_fpr_1pct"
            ),
            "default_kernel": mode_record(
                "L32",
                "lin8192_s40_compact",
                "direct_dot",
                1,
            ),
            "moderate_queue_kernel": mode_record(
                "L32",
                "lin8192_s40_compact",
                "packed_matmul",
                8,
            ),
            "communication_saver_kernel": (
                mode_record(
                    "L32",
                    "lin8192_s40_compact",
                    "packed_matmul",
                    32,
                )
            ),
        },
        "L32_HIGH_RECALL": {
            "model_id": "L32",
            "context_id": (
                L32_high_recall_context
            ),
            "threshold_policy": (
                "target_fpr_2pct"
            ),
            "default_kernel": mode_record(
                "L32",
                L32_high_recall_context,
                "direct_dot",
                1,
            ),
            "moderate_queue_kernel": mode_record(
                "L32",
                L32_high_recall_context,
                "packed_matmul",
                8,
            ),
            "communication_saver_kernel": (
                mode_record(
                    "L32",
                    L32_high_recall_context,
                    "packed_matmul",
                    32,
                )
            ),
        },
        "kernel_policy_note": (
            "Direct encrypted dot product is the low-latency path. "
            "Packed matrix multiplication is retained for communication "
            "amortization and must include queue-fill delay in Phase 2C."
        ),
    }


def create_figures(
    config: TargetedConfig,
    fidelity: pd.DataFrame,
    performance: pd.DataFrame,
    memory: pd.DataFrame,
) -> None:
    figures = config.output_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # Fidelity
    plot = fidelity.copy()
    labels = (
        plot["model_id"].astype(str)
        + "\n"
        + plot["context_id"].astype(str)
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, plot["logit_mae"])
    ax.set_yscale("log")
    ax.set_ylabel("Logit MAE")
    ax.set_title(
        "Targeted CKKS plaintext-versus-encrypted fidelity"
    )
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(
        figures / "fidelity_logit_mae.png",
        dpi=config.figure_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Latency and throughput for each model.
    for model_id in ("L24", "L32"):
        model_frame = performance[
            performance["model_id"].eq(
                model_id
            )
        ].copy()

        for metric, ylabel, filename in (
            (
                "total_seconds_mean",
                "Mean total seconds",
                f"{model_id}_latency.png",
            ),
            (
                "throughput_flows_per_second_mean",
                "Flows per second",
                f"{model_id}_throughput.png",
            ),
            (
                "mean_total_bytes_per_flow",
                "Ciphertext bytes per flow",
                f"{model_id}_bytes_per_flow.png",
            ),
        ):
            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            for context_id, group in (
                model_frame.groupby("context_id")
            ):
                direct = group[
                    group["kernel"].eq(
                        "direct_dot"
                    )
                ]
                packed = group[
                    group["kernel"].eq(
                        "packed_matmul"
                    )
                ].sort_values("batch_size")

                if not direct.empty:
                    ax.scatter(
                        [1],
                        [direct.iloc[0][metric]],
                        label=(
                            context_id
                            + " direct"
                        ),
                    )

                if not packed.empty:
                    ax.plot(
                        packed["batch_size"],
                        packed[metric],
                        marker="o",
                        label=(
                            context_id
                            + " packed"
                        ),
                    )

            ax.set_xlabel(
                "Flows per encrypted operation"
            )
            ax.set_ylabel(ylabel)
            ax.set_title(
                f"{model_id}: {ylabel}"
            )
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(
                figures / filename,
                dpi=config.figure_dpi,
                bbox_inches="tight",
            )
            plt.close(fig)

    # Memory
    successful_memory = memory[
        memory["success"].eq(True)
    ].copy()

    if not successful_memory.empty:
        labels = (
            successful_memory[
                "model_id"
            ].astype(str)
            + "\n"
            + successful_memory[
                "context_id"
            ].astype(str)
            + "\n"
            + successful_memory[
                "kernel"
            ].astype(str)
            + "-b"
            + successful_memory[
                "batch_size"
            ].astype(str)
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(
            labels,
            successful_memory[
                "operation_peak_delta_from_context_bytes"
            ]
            / (1024 ** 2),
        )
        ax.set_ylabel(
            "Operation peak RSS delta (MiB)"
        )
        ax.set_title(
            "Fresh-process CKKS operation memory"
        )
        ax.tick_params(axis="x", rotation=70)
        fig.tight_layout()
        fig.savefig(
            figures / "operation_memory_delta.png",
            dpi=config.figure_dpi,
            bbox_inches="tight",
        )
        plt.close(fig)


def create_evaluation_bundle(
    config: TargetedConfig,
) -> Path:
    bundle = (
        config.phase1_root.parent
        / "Adaptive_CKKS_InSDN_"
        "Phase2B_Targeted_Evaluation.zip"
    )

    files = [
        "phase2b_targeted_gate.json",
        "01_profiles/frozen_profiles.json",
        "01_profiles/plaintext_metrics.json",
        "02_context_validation/context_validation.csv",
        "03_fidelity/fidelity_all.csv",
        "04_performance/performance_all.csv",
        "05_memory/memory_all.csv",
        "tables/fidelity_summary.csv",
        "tables/performance_summary.csv",
        "tables/memory_summary.csv",
        "tables/profile_acceptance.csv",
        "final_profiles/final_linear_profiles.json",
        "manifests/environment.json",
        "manifests/run_summary.json",
        "manifests/generated_files_manifest.json",
        "logs/phase2b_targeted.log",
    ]

    with zipfile.ZipFile(
        bundle,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for relative in files:
            path = config.output_root / relative

            if path.exists():
                archive.write(
                    path,
                    arcname=(
                        "Phase2B_Targeted/"
                        + relative
                    ),
                )

    return bundle


def run_report(
    config: TargetedConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    tables = config.output_root / "tables"
    final_profiles_dir = (
        config.output_root
        / "final_profiles"
    )
    manifests = config.output_root / "manifests"

    for directory in (
        tables,
        final_profiles_dir,
        manifests,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    fidelity_raw = pd.read_csv(
        config.output_root
        / "03_fidelity"
        / "fidelity_all.csv"
    )
    performance_raw = pd.read_csv(
        config.output_root
        / "04_performance"
        / "performance_all.csv"
    )
    memory_raw = pd.read_csv(
        config.output_root
        / "05_memory"
        / "memory_all.csv"
    )

    fidelity = summarize_fidelity(
        fidelity_raw
    )
    performance = summarize_performance(
        performance_raw
    )
    acceptance = acceptance_rows(
        fidelity,
        config,
    )

    fidelity.to_csv(
        tables / "fidelity_summary.csv",
        index=False,
    )
    performance.to_csv(
        tables / "performance_summary.csv",
        index=False,
    )
    memory_raw.to_csv(
        tables / "memory_summary.csv",
        index=False,
    )
    acceptance.to_csv(
        tables / "profile_acceptance.csv",
        index=False,
    )

    final_profiles = choose_final_profiles(
        acceptance,
        performance,
        memory_raw,
    )
    atomic_json_dump(
        final_profiles,
        final_profiles_dir
        / "final_linear_profiles.json",
    )

    create_figures(
        config,
        fidelity,
        performance,
        memory_raw,
    )

    required_profiles = acceptance[
        acceptance["required"].eq(True)
    ]
    required_ready = bool(
        len(required_profiles) == 3
        and required_profiles[
            "accepted"
        ].all()
    )

    status = (
        "READY_FOR_PHASE2C_LINEAR"
        if required_ready
        else "CHECK_REQUIRED"
    )

    gate = {
        "status": status,
        "fidelity_samples": (
            config.fidelity_samples
        ),
        "benchmark_repeats": (
            config.benchmark_repeats
        ),
        "required_profiles_ready": (
            required_ready
        ),
        "accepted_profiles": (
            acceptance[
                acceptance["accepted"].eq(
                    True
                )
            ]["profile"].tolist()
        ),
        "rejected_profiles": (
            acceptance[
                acceptance["accepted"].eq(
                    False
                )
            ]["profile"].tolist()
        ),
        "final_profiles_file": str(
            final_profiles_dir
            / "final_linear_profiles.json"
        ),
        "next_phase": [
            "Implement Phase 2C adaptive linear CKKS controller.",
            "Switch among L24 balanced, L32 strict, and L32 high-recall profiles.",
            "Adapt direct-dot versus packed execution using queue, latency, and communication pressure.",
            "Measure queue-fill delay in addition to cryptographic execution time.",
            "Compare static and adaptive policies under replayed workload traces.",
        ],
    }

    gate_path = (
        config.output_root
        / "phase2b_targeted_gate.json"
    )
    atomic_json_dump(gate, gate_path)

    manifest_path = (
        manifests
        / "generated_files_manifest.json"
    )
    build_file_manifest(
        config.output_root,
        manifest_path,
    )

    bundle = create_evaluation_bundle(config)
    gate["evaluation_bundle"] = str(bundle)
    atomic_json_dump(gate, gate_path)

    logger.info(
        "Targeted confirmation finished: %s",
        status,
    )
    logger.info(
        "Evaluation bundle: %s",
        bundle,
    )

    return gate


# =====================================================================
# MAIN RUNNER
# =====================================================================

STAGES = (
    "profile_freeze",
    "context_validation",
    "fidelity",
    "performance",
    "memory",
    "report",
)


def create_output_directories(
    output_root: Path,
) -> None:
    for relative in (
        "checkpoints",
        "logs",
        "manifests",
        "01_profiles",
        "02_context_validation",
        "03_fidelity",
        "04_performance",
        "05_memory",
        "tables",
        "figures",
        "final_profiles",
    ):
        (
            output_root / relative
        ).mkdir(
            parents=True,
            exist_ok=True,
        )


def validate_inputs(
    phase1_root: Path,
) -> None:
    required = [
        phase1_root
        / "shared"
        / "processed_arrays.npz",
        phase1_root
        / "04_linear"
        / "linear_feature_sweep.csv",
        phase1_root
        / "04_linear"
        / "linear_models.joblib",
        phase1_root
        / "Phase2_CKKS"
        / "phase2a_gate.json",
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required Phase 1/2A artifacts:\n"
            + "\n".join(missing)
        )


def maybe_mount_drive() -> None:
    try:
        from google.colab import drive
        drive.mount(
            "/content/drive",
            force_remount=False,
        )
    except Exception as exc:
        print(
            "[runner] Drive mount skipped "
            f"or unavailable: {exc}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Targeted Phase 2B confirmation for "
            "Adaptive CKKS InSDN."
        )
    )

    parser.add_argument(
        "--phase1-root",
        default=None,
    )
    parser.add_argument(
        "--output-root",
        default=None,
    )
    parser.add_argument(
        "--no-mount-drive",
        action="store_true",
    )
    parser.add_argument(
        "--stop-after",
        choices=STAGES,
        default=None,
    )
    parser.add_argument(
        "--force-section",
        default=None,
    )
    parser.add_argument(
        "--force-all",
        action="store_true",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--fidelity-samples",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--benchmark-repeats",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--warmup-repeats",
        type=int,
        default=3,
    )

    # Hidden fresh-process memory-worker arguments.
    parser.add_argument(
        "--memory-worker-spec",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--memory-worker-output",
        default=None,
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args()

    repair_working_directory()

    if args.memory_worker_spec:
        if not args.memory_worker_output:
            raise ValueError(
                "--memory-worker-output is required."
            )

        memory_worker(
            Path(args.memory_worker_spec),
            Path(args.memory_worker_output),
        )
        return

    if not args.phase1_root:
        parser.error(
            "--phase1-root is required."
        )

    if not args.no_mount_drive:
        maybe_mount_drive()
        repair_working_directory()

    phase1_root = Path(
        args.phase1_root
    ).expanduser().resolve()

    output_root = (
        Path(
            args.output_root
        ).expanduser().resolve()
        if args.output_root
        else (
            phase1_root
            / "Phase2_CKKS"
            / "Phase2B_Targeted"
        )
    )

    validate_inputs(phase1_root)
    create_output_directories(output_root)

    config = TargetedConfig(
        phase1_root=phase1_root,
        output_root=output_root,
        seed=args.seed,
        fidelity_samples=args.fidelity_samples,
        benchmark_repeats=args.benchmark_repeats,
        warmup_repeats=args.warmup_repeats,
    )

    checkpoints = CheckpointManager(
        output_root / "checkpoints"
    )
    logger = Logger(
        output_root
        / "logs"
        / "phase2b_targeted.log"
    )

    if args.force_all:
        checkpoints.invalidate_all()
    elif args.force_section:
        checkpoints.invalidate_prefix(
            args.force_section
        )

    environment = {
        "python": sys.version,
        "platform": sys.platform,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "psutil": psutil.__version__,
        "tenseal": getattr(
            ts,
            "__version__",
            "unknown",
        ),
        "cpu_count": os.cpu_count(),
        "config": config.as_dict(),
        "security_note": (
            "TenSEAL/Microsoft SEAL default security checks "
            "are used. Secret keys are generated in memory "
            "and are never saved."
        ),
    }

    atomic_json_dump(
        environment,
        output_root
        / "manifests"
        / "environment.json",
    )

    started = time.time()
    completed: dict[str, Any] = {}

    try:
        logger.info(
            "Phase 2B targeted confirmation started."
        )

        completed[
            "profile_freeze"
        ] = run_profile_freeze(
            config,
            checkpoints,
            logger,
        )
        if args.stop_after == "profile_freeze":
            print(
                json.dumps(
                    completed,
                    indent=2,
                    default=str,
                )
            )
            return

        completed[
            "context_validation"
        ] = run_context_validation(
            config,
            checkpoints,
            logger,
        )
        if args.stop_after == "context_validation":
            print(
                json.dumps(
                    completed,
                    indent=2,
                    default=str,
                )
            )
            return

        completed["fidelity"] = run_fidelity(
            config,
            checkpoints,
            logger,
        )
        if args.stop_after == "fidelity":
            print(
                json.dumps(
                    completed,
                    indent=2,
                    default=str,
                )
            )
            return

        completed[
            "performance"
        ] = run_performance(
            config,
            checkpoints,
            logger,
        )
        if args.stop_after == "performance":
            print(
                json.dumps(
                    completed,
                    indent=2,
                    default=str,
                )
            )
            return

        completed["memory"] = (
            run_memory_measurements(
                config,
                checkpoints,
                logger,
                Path(__file__).resolve(),
            )
        )
        if args.stop_after == "memory":
            print(
                json.dumps(
                    completed,
                    indent=2,
                    default=str,
                )
            )
            return

        completed["report"] = run_report(
            config,
            checkpoints,
            logger,
        )

        run_summary = {
            "started_at_unix": started,
            "finished_at_unix": time.time(),
            "completed": completed,
            "gate": str(
                output_root
                / "phase2b_targeted_gate.json"
            ),
        }
        atomic_json_dump(
            run_summary,
            output_root
            / "manifests"
            / "run_summary.json",
        )

        # Refresh the bundle so run_summary is included.
        bundle = create_evaluation_bundle(
            config
        )
        logger.info(
            "Final evaluation bundle refreshed: %s",
            bundle,
        )

        print(
            json.dumps(
                run_summary,
                indent=2,
                default=str,
            )
        )

    except Exception:
        logger.error(
            "Targeted confirmation failed:\n%s",
            traceback.format_exc(),
        )
        raise


if __name__ == "__main__":
    main()
