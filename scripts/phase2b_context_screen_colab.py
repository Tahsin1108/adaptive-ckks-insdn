#!/usr/bin/env python3
from __future__ import annotations

# =====================================================================
# ADAPTIVE CKKS InSDN — PHASE 2B SINGLE-FILE COLAB RUNNER
# =====================================================================
# Upload this one file to the Colab runtime and execute it directly.
# No ZIP extraction and no code folder in Google Drive are required.
#
# Outputs and checkpoints are still written to Google Drive.
# Secret CKKS keys are ephemeral and are never saved.
# =====================================================================

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path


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
    # Unpinned compiled packages are used so pip may select the wheel
    # compatible with the active Colab Python runtime.
    required = {
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "matplotlib": "matplotlib",
        "joblib": "joblib",
        "pyarrow": "pyarrow",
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
            "Dependency installation failed. In Colab, run "
            "`!pip install tenseal pyarrow psutil` once and rerun this file. "
            f"Active Python: {sys.version}"
        ) from exc

    os.execv(sys.executable, [sys.executable, *sys.argv])


repair_working_directory()
ensure_dependencies()




# =====================================================================
# EMBEDDED MODULE: config.py
# =====================================================================
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CKKSProfile:
    context_id: str
    model_family: str
    poly_modulus_degree: int
    coeff_mod_bit_sizes: tuple[int, ...]
    scale_bits: int
    description: str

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


LINEAR_CONTEXTS = (
    CKKSProfile(
        "lin8192_s30_compact",
        "linear",
        8192,
        (50, 30, 50),
        30,
        "Compact low-precision linear profile.",
    ),
    CKKSProfile(
        "lin8192_s35_compact",
        "linear",
        8192,
        (55, 35, 55),
        35,
        "Compact medium-precision linear profile.",
    ),
    CKKSProfile(
        "lin8192_s40_compact",
        "linear",
        8192,
        (60, 40, 60),
        40,
        "Compact high-precision linear profile.",
    ),
    CKKSProfile(
        "lin8192_s40_standard",
        "linear",
        8192,
        (60, 40, 40, 60),
        40,
        "TenSEAL documentation-style high-precision profile.",
    ),
)

SQUARE_CONTEXTS = (
    CKKSProfile(
        "sq8192_s30",
        "square",
        8192,
        (50, 30, 30, 30, 50),
        30,
        "Low-degree square MLP on N=8192.",
    ),
    CKKSProfile(
        "sq16384_s30",
        "square",
        16384,
        (60, 30, 30, 30, 30, 60),
        30,
        "Square MLP at lower precision on N=16384.",
    ),
    CKKSProfile(
        "sq16384_s35",
        "square",
        16384,
        (60, 35, 35, 35, 35, 60),
        35,
        "Square MLP at medium precision on N=16384.",
    ),
    CKKSProfile(
        "sq16384_s40",
        "square",
        16384,
        (60, 40, 40, 40, 40, 60),
        40,
        "Square MLP at high precision on N=16384.",
    ),
)


@dataclass(frozen=True)
class Phase2BConfig:
    phase1_root: Path
    output_root: Path
    preset: str
    seed: int
    fidelity_samples: int
    benchmark_repeats: int
    warmup_repeats: int
    linear_batch_sizes: tuple[int, ...]
    square_batch_sizes: tuple[int, ...]
    linear_contexts: tuple[CKKSProfile, ...] = LINEAR_CONTEXTS
    square_contexts: tuple[CKKSProfile, ...] = SQUARE_CONTEXTS
    linear_agreement_target: float = 0.999
    square_agreement_target: float = 0.995
    linear_max_logit_mae: float = 1e-3
    square_max_logit_mae: float = 1e-2
    progress_interval: int = 8
    figure_dpi: int = 1200

    @classmethod
    def for_preset(
        cls,
        phase1_root: Path,
        output_root: Path,
        preset: str,
        seed: int = 42,
        fidelity_samples: int | None = None,
        benchmark_repeats: int | None = None,
    ) -> "Phase2BConfig":
        if preset == "quick":
            defaults = {
                "fidelity_samples": 48,
                "benchmark_repeats": 3,
                "warmup_repeats": 1,
                "linear_batch_sizes": (1, 8, 32),
                "square_batch_sizes": (1, 4),
            }
        else:
            defaults = {
                "fidelity_samples": 192,
                "benchmark_repeats": 10,
                "warmup_repeats": 2,
                "linear_batch_sizes": (1, 8, 16, 32, 64),
                "square_batch_sizes": (1, 4, 8, 16),
            }
        if fidelity_samples is not None:
            defaults["fidelity_samples"] = fidelity_samples
        if benchmark_repeats is not None:
            defaults["benchmark_repeats"] = benchmark_repeats
        return cls(
            phase1_root=phase1_root,
            output_root=output_root,
            preset=preset,
            seed=seed,
            **defaults,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "phase1_root": str(self.phase1_root),
            "output_root": str(self.output_root),
            "preset": self.preset,
            "seed": self.seed,
            "fidelity_samples": self.fidelity_samples,
            "benchmark_repeats": self.benchmark_repeats,
            "warmup_repeats": self.warmup_repeats,
            "linear_batch_sizes": list(self.linear_batch_sizes),
            "square_batch_sizes": list(self.square_batch_sizes),
            "linear_contexts": [p.as_dict() for p in self.linear_contexts],
            "square_contexts": [p.as_dict() for p in self.square_contexts],
            "linear_agreement_target": self.linear_agreement_target,
            "square_agreement_target": self.square_agreement_target,
            "linear_max_logit_mae": self.linear_max_logit_mae,
            "square_max_logit_mae": self.square_max_logit_mae,
            "progress_interval": self.progress_interval,
            "figure_dpi": self.figure_dpi,
        }



# =====================================================================
# EMBEDDED MODULE: io_utils.py
# =====================================================================
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        delete=False,
        dir=path.parent,
        prefix=path.name,
        suffix=".tmp",
    ) as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, default=str)
        temporary = handle.name
    os.replace(temporary, path)


def build_file_manifest(root: Path, output_path: Path) -> dict[str, Any]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() != output_path.resolve():
            files[str(path.relative_to(root))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    payload = {"root": str(root), "files": files}
    atomic_json_dump(payload, output_path)
    return payload



# =====================================================================
# EMBEDDED MODULE: checkpoints.py
# =====================================================================
import json
import time
from pathlib import Path
from typing import Any, Iterable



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



# =====================================================================
# EMBEDDED MODULE: metrics.py
# =====================================================================
import numpy as np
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


def probability_to_logit(probability: float) -> float:
    p = min(max(float(probability), 1e-15), 1.0 - 1e-15)
    return float(np.log(p / (1.0 - p)))


def sigmoid(logits):
    logits = np.asarray(logits, dtype=np.float64)
    positive = logits >= 0
    result = np.empty_like(logits)
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_x = np.exp(logits[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    return result


def threshold_max_macro_f1(y_true, probabilities) -> float:
    candidates = np.unique(
        np.quantile(probabilities, np.linspace(0.001, 0.999, 1000))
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


def threshold_for_target_fpr(y_true, probabilities, target_fpr) -> float:
    normal_scores = probabilities[y_true == 0]
    if len(normal_scores) == 0:
        return 0.5
    return float(np.quantile(normal_scores, 1.0 - target_fpr))


def binary_metrics_from_logits(y_true, logits, logit_threshold) -> dict:
    logits = np.asarray(logits, dtype=np.float64)
    probabilities = sigmoid(logits)
    predictions = (logits >= logit_threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                y_true, predictions, average="weighted", zero_division=0
            )
        ),
        "precision_attack": float(
            precision_score(
                y_true, predictions, pos_label=1, zero_division=0
            )
        ),
        "recall_attack": float(
            recall_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fidelity_summary(plain, encrypted) -> dict:
    plain = np.asarray(plain, dtype=np.float64)
    encrypted = np.asarray(encrypted, dtype=np.float64)
    error = encrypted - plain
    return {
        "logit_mae": float(np.mean(np.abs(error))),
        "logit_rmse": float(np.sqrt(np.mean(error ** 2))),
        "logit_max_abs_error": float(np.max(np.abs(error))),
        "logit_mean_signed_error": float(np.mean(error)),
        "logit_std_error": float(np.std(error, ddof=1))
        if len(error) > 1 else 0.0,
    }



# =====================================================================
# EMBEDDED MODULE: memory.py
# =====================================================================
import threading
import time

import psutil


class PeakRSSMonitor:
    def __init__(self, interval_seconds: float = 0.01):
        self.interval_seconds = interval_seconds
        self.process = psutil.Process()
        self.start_rss = 0
        self.peak_rss = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        while not self._stop.is_set():
            rss = self.process.memory_info().rss
            self.peak_rss = max(self.peak_rss, rss)
            time.sleep(self.interval_seconds)

    def __enter__(self):
        self.start_rss = self.process.memory_info().rss
        self.peak_rss = self.start_rss
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._sample, daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    @property
    def peak_delta_bytes(self) -> int:
        return max(0, self.peak_rss - self.start_rss)



# =====================================================================
# EMBEDDED MODULE: data.py
# =====================================================================
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd



@dataclass
class FrozenModel:
    model_id: str
    source_model_key: str
    family: str
    feature_count: int
    feature_names: list[str]
    weights: np.ndarray | None
    bias: float | None
    fc1_weight: np.ndarray | None
    fc1_bias: np.ndarray | None
    fc2_weight: np.ndarray | None
    fc2_bias: np.ndarray | None
    probability_thresholds: dict[str, float]
    logit_thresholds: dict[str, float]
    plain_val_logits: np.ndarray
    plain_test_logits: np.ndarray


@dataclass
class Phase1Data:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    family_test: np.ndarray
    feature_names: list[str]
    L24: FrozenModel
    L32: FrozenModel
    S16: FrozenModel


def _choose_linear_model(
    sweep: pd.DataFrame,
    registry: dict,
    feature_count: int,
):
    candidates = sweep[sweep["feature_count"].eq(feature_count)].sort_values(
        ["val_macro_f1", "val_fpr", "val_pr_auc", "seed"],
        ascending=[False, True, False, True],
    )
    row = candidates.iloc[0]
    key = str(row["model_key"])
    return key, registry[key]["model"]


def _linear_frozen(
    model_id: str,
    source_model_key: str,
    model,
    feature_count: int,
    feature_names: list[str],
    X_val,
    X_test,
    y_val,
):
    val_logits = model.decision_function(X_val[:, :feature_count])
    test_logits = model.decision_function(X_test[:, :feature_count])
    val_prob = model.predict_proba(X_val[:, :feature_count])[:, 1]
    thresholds = {
        "max_macro_f1": threshold_max_macro_f1(y_val, val_prob),
        "target_fpr_1pct": threshold_for_target_fpr(y_val, val_prob, 0.01),
        "target_fpr_2pct": threshold_for_target_fpr(y_val, val_prob, 0.02),
    }
    return FrozenModel(
        model_id=model_id,
        source_model_key=source_model_key,
        family="linear",
        feature_count=feature_count,
        feature_names=feature_names[:feature_count],
        weights=model.coef_.reshape(-1).astype(np.float64),
        bias=float(model.intercept_.reshape(-1)[0]),
        fc1_weight=None,
        fc1_bias=None,
        fc2_weight=None,
        fc2_bias=None,
        probability_thresholds=thresholds,
        logit_thresholds={
            name: probability_to_logit(value)
            for name, value in thresholds.items()
        },
        plain_val_logits=val_logits.astype(np.float64),
        plain_test_logits=test_logits.astype(np.float64),
    )


def load_phase1_data(phase1_root: Path) -> Phase1Data:
    arrays = np.load(
        phase1_root / "shared" / "processed_arrays.npz",
        allow_pickle=True,
    )
    X_train = arrays["X_train"]
    X_val = arrays["X_val"]
    X_test = arrays["X_test"]
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]
    family_test = arrays["family_test"]
    feature_names = arrays["selected_feature_names"].tolist()

    sweep = pd.read_csv(
        phase1_root / "04_linear" / "linear_feature_sweep.csv"
    )
    registry = joblib.load(
        phase1_root / "04_linear" / "linear_models.joblib"
    )
    key24, model24 = _choose_linear_model(sweep, registry, 24)
    key32, model32 = _choose_linear_model(sweep, registry, 32)

    L24 = _linear_frozen(
        "L24", key24, model24, 24, feature_names, X_val, X_test, y_val
    )
    L32 = _linear_frozen(
        "L32", key32, model32, 32, feature_names, X_val, X_test, y_val
    )

    square = np.load(
        phase1_root / "06_export" / "best_square_mlp_export.npz",
        allow_pickle=True,
    )
    square_features = square["feature_names"].tolist()
    fc1_weight = square["fc1_weight"].astype(np.float64)
    fc1_bias = square["fc1_bias"].astype(np.float64)
    fc2_weight = square["fc2_weight"].astype(np.float64)
    fc2_bias = square["fc2_bias"].astype(np.float64)
    square_probability_threshold = float(
        square["threshold_probability"].reshape(-1)[0]
    )

    def square_logits(X):
        hidden = (
            X[:, : len(square_features)].astype(np.float64)
            @ fc1_weight.T
            + fc1_bias
        )
        return (
            (hidden * hidden) @ fc2_weight.T + fc2_bias
        ).reshape(-1)

    S16 = FrozenModel(
        model_id="S16",
        source_model_key="best_square_mlp_export",
        family="square",
        feature_count=len(square_features),
        feature_names=square_features,
        weights=None,
        bias=None,
        fc1_weight=fc1_weight,
        fc1_bias=fc1_bias,
        fc2_weight=fc2_weight,
        fc2_bias=fc2_bias,
        probability_thresholds={
            "max_macro_f1": square_probability_threshold
        },
        logit_thresholds={
            "max_macro_f1": probability_to_logit(
                square_probability_threshold
            )
        },
        plain_val_logits=square_logits(X_val),
        plain_test_logits=square_logits(X_test),
    )

    return Phase1Data(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        family_test=family_test,
        feature_names=feature_names,
        L24=L24,
        L32=L32,
        S16=S16,
    )



# =====================================================================
# EMBEDDED MODULE: sampling.py
# =====================================================================
import numpy as np


def select_fidelity_indices(
    y: np.ndarray,
    logits: np.ndarray,
    thresholds: list[float],
    sample_size: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    sample_size = min(sample_size, n)

    near_count = sample_size // 2
    random_count = sample_size - near_count

    distance = np.min(
        np.stack(
            [np.abs(logits - threshold) for threshold in thresholds],
            axis=1,
        ),
        axis=1,
    )
    near_indices = np.argsort(distance)[:near_count]

    remaining = np.setdiff1d(
        np.arange(n), near_indices, assume_unique=False
    )
    attack = remaining[y[remaining] == 1]
    normal = remaining[y[remaining] == 0]
    attack_count = random_count // 2
    normal_count = random_count - attack_count

    selected_attack = rng.choice(
        attack,
        size=min(attack_count, len(attack)),
        replace=False,
    )
    selected_normal = rng.choice(
        normal,
        size=min(normal_count, len(normal)),
        replace=False,
    )
    selected = np.unique(
        np.concatenate([near_indices, selected_attack, selected_normal])
    )

    if len(selected) < sample_size:
        extras = np.setdiff1d(np.arange(n), selected)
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
# EMBEDDED MODULE: ckks.py
# =====================================================================
import time
from dataclasses import dataclass
from typing import Any

import tenseal as ts



MAX_TOTAL_MODULUS_BITS_128 = {
    8192: 218,
    16384: 438,
}


@dataclass
class ContextBuild:
    context: Any | None
    metadata: dict


def _serialize_sizes(context) -> tuple[int | None, int | None]:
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


def create_context(profile: CKKSProfile) -> ContextBuild:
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
                profile.poly_modulus_degree, 0
            )
        ),
        "accepted_by_tenseal_default_security": False,
    }
    started = time.perf_counter()
    try:
        context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=profile.poly_modulus_degree,
            coeff_mod_bit_sizes=list(profile.coeff_mod_bit_sizes),
        )
        context.global_scale = 2 ** profile.scale_bits
        context.generate_galois_keys()
        metadata["context_and_galois_key_seconds"] = (
            time.perf_counter() - started
        )
        metadata["accepted_by_tenseal_default_security"] = True
        secret_size, public_size = _serialize_sizes(context)
        metadata["secret_context_bytes"] = secret_size
        metadata["public_evaluation_context_bytes"] = public_size
        return ContextBuild(context, metadata)
    except Exception as exc:
        metadata["context_and_galois_key_seconds"] = (
            time.perf_counter() - started
        )
        metadata["error"] = repr(exc)
        return ContextBuild(None, metadata)



# =====================================================================
# EMBEDDED MODULE: inference.py
# =====================================================================
import numpy as np


def _tenseal():
    import tenseal as ts
    return ts


def encrypted_linear_single(context, x, weights, bias):
    ts = _tenseal()
    encrypted = ts.ckks_vector(
        context, np.asarray(x, dtype=np.float64).tolist()
    )
    result = encrypted.dot(
        np.asarray(weights, dtype=np.float64).tolist()
    )
    result += float(bias)
    return encrypted, result


def build_linear_batch_matrix(weights, batch_size: int):
    weights = np.asarray(weights, dtype=np.float64)
    feature_count = len(weights)
    matrix = np.zeros(
        (batch_size * feature_count, batch_size),
        dtype=np.float64,
    )
    for batch_index in range(batch_size):
        start = batch_index * feature_count
        matrix[
            start : start + feature_count, batch_index
        ] = weights
    return matrix


def encrypted_linear_batch(
    context,
    X,
    weights,
    bias,
    matrix=None,
):
    ts = _tenseal()
    X = np.asarray(X, dtype=np.float64)
    batch_size, feature_count = X.shape
    if matrix is None:
        matrix = build_linear_batch_matrix(weights, batch_size)
    encrypted = ts.ckks_vector(context, X.reshape(-1).tolist())
    result = encrypted.matmul(matrix.tolist())
    result += [float(bias)] * batch_size
    return encrypted, result


def encrypted_square_single(
    context,
    x,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
):
    ts = _tenseal()
    encrypted = ts.ckks_vector(
        context, np.asarray(x, dtype=np.float64).tolist()
    )
    hidden = encrypted.matmul(
        np.asarray(fc1_weight, dtype=np.float64).T.tolist()
    )
    hidden += np.asarray(fc1_bias, dtype=np.float64).tolist()
    hidden = hidden.square()
    output = hidden.matmul(
        np.asarray(fc2_weight, dtype=np.float64).T.tolist()
    )
    output += np.asarray(fc2_bias, dtype=np.float64).tolist()
    return encrypted, output


def build_square_batch_matrices(
    fc1_weight,
    fc2_weight,
    batch_size: int,
):
    fc1_weight = np.asarray(fc1_weight, dtype=np.float64)
    fc2_weight = np.asarray(fc2_weight, dtype=np.float64)
    hidden_count, feature_count = fc1_weight.shape

    first = np.zeros(
        (
            batch_size * feature_count,
            batch_size * hidden_count,
        ),
        dtype=np.float64,
    )
    second = np.zeros(
        (batch_size * hidden_count, batch_size),
        dtype=np.float64,
    )
    for batch_index in range(batch_size):
        in_start = batch_index * feature_count
        hidden_start = batch_index * hidden_count
        first[
            in_start : in_start + feature_count,
            hidden_start : hidden_start + hidden_count,
        ] = fc1_weight.T
        second[
            hidden_start : hidden_start + hidden_count,
            batch_index,
        ] = fc2_weight.reshape(-1)
    return first, second


def encrypted_square_batch(
    context,
    X,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
    matrices=None,
):
    X = np.asarray(X, dtype=np.float64)
    batch_size = len(X)
    hidden_count = len(fc1_bias)
    if matrices is None:
        matrices = build_square_batch_matrices(
            fc1_weight, fc2_weight, batch_size
        )
    first, second = matrices

    ts = _tenseal()
    encrypted = ts.ckks_vector(context, X.reshape(-1).tolist())
    hidden = encrypted.matmul(first.tolist())
    hidden += np.tile(
        np.asarray(fc1_bias, dtype=np.float64), batch_size
    ).tolist()
    hidden = hidden.square()
    output = hidden.matmul(second.tolist())
    output += [float(np.asarray(fc2_bias).reshape(-1)[0])] * batch_size
    return encrypted, output



# =====================================================================
# EMBEDDED MODULE: profile_freeze.py
# =====================================================================
from pathlib import Path
from typing import Any

import numpy as np



def _model_dict(model):
    return {
        "model_id": model.model_id,
        "source_model_key": model.source_model_key,
        "family": model.family,
        "feature_count": model.feature_count,
        "feature_names": model.feature_names,
        "probability_thresholds": model.probability_thresholds,
        "logit_thresholds": model.logit_thresholds,
    }


def run_profile_freeze(
    config: Phase2BConfig,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    output = config.output_root / "01_profiles"
    output.mkdir(parents=True, exist_ok=True)
    profiles_path = output / "frozen_profiles.json"
    samples_path = output / "fidelity_sample_indices.npz"
    plain_metrics_path = output / "plaintext_profile_metrics.json"

    source_paths = [
        config.phase1_root / "shared" / "processed_arrays.npz",
        config.phase1_root / "04_linear" / "linear_feature_sweep.csv",
        config.phase1_root / "04_linear" / "linear_models.joblib",
        config.phase1_root
        / "06_export"
        / "best_square_mlp_export.npz",
        config.phase1_root / "Phase2_CKKS" / "phase2a_gate.json",
    ]
    signature = {
        **config.as_dict(),
        "source_hashes": {
            str(path.relative_to(config.phase1_root)): sha256_file(path)
            for path in source_paths
        },
    }
    required = [profiles_path, samples_path, plain_metrics_path]
    if checkpoints.valid("profile_freeze", signature, required):
        logger.info("Profile freeze checkpoint valid; skipping.")
        return {"status": "skipped", "profiles": str(profiles_path)}

    import json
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
    models = [data.L24, data.L32, data.S16]

    profile_payload = {
        "phase2a_status": phase2a_gate["status"],
        "models": [_model_dict(model) for model in models],
        "operational_profiles": {
            "L24_BALANCED_2PCT": {
                "model_id": data.L24.model_id,
                "threshold_policy": "target_fpr_2pct",
            },
            "L32_STRICT_1PCT": {
                "model_id": data.L32.model_id,
                "threshold_policy": "target_fpr_1pct",
            },
            "L32_HIGH_RECALL_2PCT": {
                "model_id": data.L32.model_id,
                "threshold_policy": "target_fpr_2pct",
            },
            "L32_MAX_MACRO_F1": {
                "model_id": data.L32.model_id,
                "threshold_policy": "max_macro_f1",
            },
            "S16_SQUARE_MAX_MACRO_F1": {
                "model_id": data.S16.model_id,
                "threshold_policy": "max_macro_f1",
                "role": "experimental_nonlinear_feasibility_baseline",
            },
        },
        "methodological_note": (
            "S16 is benchmarked for CKKS feasibility but is not assumed "
            "to be more accurate than the linear profiles."
        ),
    }
    atomic_json_dump(profile_payload, profiles_path)

    metrics_payload = {}
    for model in models:
        metrics_payload[model.model_id] = {}
        for policy, threshold in model.logit_thresholds.items():
            metrics_payload[model.model_id][policy] = (
                binary_metrics_from_logits(
                    data.y_test,
                    model.plain_test_logits,
                    threshold,
                )
            )
    atomic_json_dump(metrics_payload, plain_metrics_path)

    idx24 = select_fidelity_indices(
        data.y_test,
        data.L24.plain_test_logits,
        list(data.L24.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed,
    )
    idx32 = select_fidelity_indices(
        data.y_test,
        data.L32.plain_test_logits,
        list(data.L32.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed + 1,
    )
    idx16 = select_fidelity_indices(
        data.y_test,
        data.S16.plain_test_logits,
        list(data.S16.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed + 2,
    )
    np.savez_compressed(
        samples_path,
        L24_indices=idx24,
        L32_indices=idx32,
        S16_indices=idx16,
    )

    checkpoints.mark(
        "profile_freeze",
        signature,
        required,
        metadata={
            "L24_model": data.L24.source_model_key,
            "L32_model": data.L32.source_model_key,
            "fidelity_samples": config.fidelity_samples,
        },
    )
    return {
        "status": "completed",
        "profiles": str(profiles_path),
        "samples": str(samples_path),
    }



# =====================================================================
# EMBEDDED MODULE: context_validation.py
# =====================================================================
import time
from typing import Any

import numpy as np
import pandas as pd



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



# =====================================================================
# EMBEDDED MODULE: fidelity.py
# =====================================================================
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd



def _run_model_context(
    config: Phase2BConfig,
    model: FrozenModel,
    context_profile: CKKSProfile,
    X: np.ndarray,
    y: np.ndarray,
    families: np.ndarray,
    indices: np.ndarray,
    output_path: Path,
    logger,
):
    build = create_context(context_profile)
    if build.context is None:
        pd.DataFrame(
            [
                {
                    "context_id": context_profile.context_id,
                    "model_id": model.model_id,
                    "success": False,
                    "error": build.metadata.get("error"),
                }
            ]
        ).to_csv(output_path, index=False)
        return

    rows = []
    with PeakRSSMonitor() as monitor:
        for position, index in enumerate(indices):
            x = X[index, : model.feature_count]
            started = time.perf_counter()
            if model.family == "linear":
                encrypted, result = encrypted_linear_single(
                    build.context, x, model.weights, model.bias
                )
            else:
                encrypted, result = encrypted_square_single(
                    build.context,
                    x,
                    model.fc1_weight,
                    model.fc1_bias,
                    model.fc2_weight,
                    model.fc2_bias,
                )
            total_seconds = time.perf_counter() - started

            decrypt_started = time.perf_counter()
            decrypted = float(result.decrypt()[0])
            decrypt_seconds = time.perf_counter() - decrypt_started
            plain = float(model.plain_test_logits[index])

            row = {
                "success": True,
                "context_id": context_profile.context_id,
                "model_id": model.model_id,
                "sample_position": position,
                "test_index": int(index),
                "true_label": int(y[index]),
                "attack_family": str(families[index]),
                "plain_logit": plain,
                "encrypted_logit": decrypted,
                "signed_error": decrypted - plain,
                "abs_error": abs(decrypted - plain),
                "total_encrypt_evaluate_seconds": total_seconds,
                "decrypt_seconds": decrypt_seconds,
                "input_ciphertext_bytes": len(encrypted.serialize()),
                "output_ciphertext_bytes": len(result.serialize()),
            }
            for policy, threshold in model.logit_thresholds.items():
                plain_pred = int(plain >= threshold)
                encrypted_pred = int(decrypted >= threshold)
                row[f"plain_pred__{policy}"] = plain_pred
                row[f"encrypted_pred__{policy}"] = encrypted_pred
                row[f"flip__{policy}"] = int(
                    plain_pred != encrypted_pred
                )
                row[f"fp_flip__{policy}"] = int(
                    plain_pred == 0
                    and encrypted_pred == 1
                    and y[index] == 0
                )
                row[f"fn_flip__{policy}"] = int(
                    plain_pred == 1
                    and encrypted_pred == 0
                    and y[index] == 1
                )
            rows.append(row)
            if (
                (position + 1) % config.progress_interval == 0
                or position + 1 == len(indices)
            ):
                logger.info(
                    "%s / %s: %d/%d encrypted samples",
                    model.model_id,
                    context_profile.context_id,
                    position + 1,
                    len(indices),
                )

    frame = pd.DataFrame(rows)
    frame["peak_rss_delta_bytes_combination"] = (
        monitor.peak_delta_bytes
    )
    frame.to_csv(output_path, index=False)


def run_fidelity_stage(
    config: Phase2BConfig,
    checkpoints: CheckpointManager,
    logger,
    family: str,
) -> dict[str, Any]:
    is_linear = family == "linear"
    output = config.output_root / (
        "03_linear_fidelity" if is_linear else "05_square_fidelity"
    )
    output.mkdir(parents=True, exist_ok=True)

    data = load_phase1_data(config.phase1_root)
    samples = np.load(
        config.output_root
        / "01_profiles"
        / "fidelity_sample_indices.npz"
    )
    models = [data.L24, data.L32] if is_linear else [data.S16]
    contexts = (
        config.linear_contexts if is_linear else config.square_contexts
    )

    generated = []
    for model in models:
        indices = samples[f"{model.model_id}_indices"]
        for context_profile in contexts:
            name = (
                f"{family}_fidelity__{model.model_id}"
                f"__{context_profile.context_id}"
            )
            result_path = output / (
                f"{model.model_id}__{context_profile.context_id}.csv"
            )
            signature = {
                **config.as_dict(),
                "model_id": model.model_id,
                "context": context_profile.as_dict(),
                "processed_arrays_sha256": sha256_file(
                    config.phase1_root
                    / "shared"
                    / "processed_arrays.npz"
                ),
            }
            if checkpoints.valid(name, signature, [result_path]):
                logger.info(
                    "%s checkpoint valid; skipping.", name
                )
            else:
                logger.info("Starting %s", name)
                _run_model_context(
                    config,
                    model,
                    context_profile,
                    data.X_test,
                    data.y_test,
                    data.family_test,
                    indices,
                    result_path,
                    logger,
                )
                checkpoints.mark(
                    name,
                    signature,
                    [result_path],
                )
            generated.append(result_path)

    combined = []
    for path in generated:
        frame = pd.read_csv(path)
        if "success" in frame.columns:
            combined.append(frame)
    combined_path = output / f"{family}_fidelity_all.csv"
    pd.concat(combined, ignore_index=True).to_csv(
        combined_path, index=False
    )
    return {
        "status": "completed",
        "combined": str(combined_path),
        "combinations": len(generated),
    }


def summarize_fidelity(frame: pd.DataFrame) -> pd.DataFrame:
    base_columns = [
        "model_id",
        "context_id",
        "samples",
        "logit_mae",
        "logit_rmse",
        "logit_max_abs_error",
        "logit_mean_signed_error",
        "logit_std_error",
        "mean_total_seconds",
        "p95_total_seconds",
        "mean_decrypt_seconds",
        "mean_input_ciphertext_bytes",
        "mean_output_ciphertext_bytes",
        "peak_rss_delta_bytes",
    ]
    rows = []
    successes = frame[frame["success"].eq(True)].copy()
    for (model_id, context_id), group in successes.groupby(
        ["model_id", "context_id"]
    ):
        row = {
            "model_id": model_id,
            "context_id": context_id,
            "samples": len(group),
            **fidelity_summary(
                group["plain_logit"],
                group["encrypted_logit"],
            ),
            "mean_total_seconds": float(
                group["total_encrypt_evaluate_seconds"].mean()
            ),
            "p95_total_seconds": float(
                group["total_encrypt_evaluate_seconds"].quantile(0.95)
            ),
            "mean_decrypt_seconds": float(
                group["decrypt_seconds"].mean()
            ),
            "mean_input_ciphertext_bytes": float(
                group["input_ciphertext_bytes"].mean()
            ),
            "mean_output_ciphertext_bytes": float(
                group["output_ciphertext_bytes"].mean()
            ),
            "peak_rss_delta_bytes": int(
                group["peak_rss_delta_bytes_combination"].max()
            ),
        }
        flip_columns = [
            column for column in group.columns
            if column.startswith("flip__")
        ]
        for column in flip_columns:
            policy = column.split("__", 1)[1]
            row[f"agreement__{policy}"] = float(
                1.0 - group[column].mean()
            )
            row[f"flips__{policy}"] = int(group[column].sum())
            row[f"fp_flips__{policy}"] = int(
                group[f"fp_flip__{policy}"].sum()
            )
            row[f"fn_flips__{policy}"] = int(
                group[f"fn_flip__{policy}"].sum()
            )
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=base_columns)
    return pd.DataFrame(rows)



# =====================================================================
# EMBEDDED MODULE: packing.py
# =====================================================================
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd



def _linear_plain(model, X):
    return X[:, : model.feature_count].astype(np.float64) @ model.weights + model.bias


def _square_plain(model, X):
    X = X[:, : model.feature_count].astype(np.float64)
    hidden = X @ model.fc1_weight.T + model.fc1_bias
    return (
        (hidden * hidden) @ model.fc2_weight.T + model.fc2_bias
    ).reshape(-1)


def _benchmark_combination(
    config: Phase2BConfig,
    model: FrozenModel,
    context_profile: CKKSProfile,
    X_batch: np.ndarray,
    batch_size: int,
    logger,
):
    build = create_context(context_profile)
    if build.context is None:
        return pd.DataFrame(
            [
                {
                    "success": False,
                    "model_id": model.model_id,
                    "context_id": context_profile.context_id,
                    "batch_size": batch_size,
                    "error": build.metadata.get("error"),
                }
            ]
        )

    if model.family == "linear":
        matrix = build_linear_batch_matrix(
            model.weights, batch_size
        )
        expected = _linear_plain(model, X_batch)

        def operation():
            return encrypted_linear_batch(
                build.context,
                X_batch[:, : model.feature_count],
                model.weights,
                model.bias,
                matrix=matrix,
            )
    else:
        matrices = build_square_batch_matrices(
            model.fc1_weight,
            model.fc2_weight,
            batch_size,
        )
        expected = _square_plain(model, X_batch)

        def operation():
            return encrypted_square_batch(
                build.context,
                X_batch[:, : model.feature_count],
                model.fc1_weight,
                model.fc1_bias,
                model.fc2_weight,
                model.fc2_bias,
                matrices=matrices,
            )

    for _ in range(config.warmup_repeats):
        _, warm_result = operation()
        warm_result.decrypt()

    rows = []
    with PeakRSSMonitor() as monitor:
        for repeat in range(config.benchmark_repeats):
            started = time.perf_counter()
            encrypted, result = operation()
            encrypt_and_evaluate = time.perf_counter() - started

            decrypt_started = time.perf_counter()
            decrypted = np.asarray(
                result.decrypt()[:batch_size], dtype=np.float64
            )
            decrypt_seconds = time.perf_counter() - decrypt_started
            error = decrypted - expected
            rows.append(
                {
                    "success": True,
                    "model_id": model.model_id,
                    "context_id": context_profile.context_id,
                    "repeat": repeat,
                    "batch_size": batch_size,
                    "flat_input_slots": (
                        batch_size * model.feature_count
                    ),
                    "slot_capacity": context_profile.slot_count,
                    "encrypt_evaluate_seconds": encrypt_and_evaluate,
                    "decrypt_seconds": decrypt_seconds,
                    "total_seconds": (
                        encrypt_and_evaluate + decrypt_seconds
                    ),
                    "throughput_flows_per_second": (
                        batch_size
                        / max(
                            encrypt_and_evaluate + decrypt_seconds,
                            1e-15,
                        )
                    ),
                    "input_ciphertext_bytes": len(
                        encrypted.serialize()
                    ),
                    "output_ciphertext_bytes": len(
                        result.serialize()
                    ),
                    "input_bytes_per_flow": (
                        len(encrypted.serialize()) / batch_size
                    ),
                    "output_bytes_per_flow": (
                        len(result.serialize()) / batch_size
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
                }
            )
    frame = pd.DataFrame(rows)
    frame["peak_rss_delta_bytes_combination"] = (
        monitor.peak_delta_bytes
    )
    return frame


def run_packing_stage(
    config: Phase2BConfig,
    checkpoints: CheckpointManager,
    logger,
    family: str,
) -> dict[str, Any]:
    is_linear = family == "linear"
    output = config.output_root / (
        "04_linear_packing" if is_linear else "06_square_packing"
    )
    output.mkdir(parents=True, exist_ok=True)

    data = load_phase1_data(config.phase1_root)
    models = [data.L24, data.L32] if is_linear else [data.S16]
    contexts = (
        config.linear_contexts if is_linear else config.square_contexts
    )
    batch_sizes = (
        config.linear_batch_sizes
        if is_linear
        else config.square_batch_sizes
    )

    rng = np.random.default_rng(config.seed + (10 if is_linear else 20))
    generated = []
    for model in models:
        for context_profile in contexts:
            for batch_size in batch_sizes:
                flat_slots = batch_size * model.feature_count
                if flat_slots > context_profile.slot_count:
                    logger.info(
                        "Skipping %s/%s batch %d: %d slots > %d",
                        model.model_id,
                        context_profile.context_id,
                        batch_size,
                        flat_slots,
                        context_profile.slot_count,
                    )
                    continue

                name = (
                    f"{family}_packing__{model.model_id}"
                    f"__{context_profile.context_id}__b{batch_size}"
                )
                result_path = output / (
                    f"{model.model_id}__{context_profile.context_id}"
                    f"__batch{batch_size}.csv"
                )
                signature = {
                    **config.as_dict(),
                    "model_id": model.model_id,
                    "context": context_profile.as_dict(),
                    "batch_size": batch_size,
                    "processed_arrays_sha256": sha256_file(
                        config.phase1_root
                        / "shared"
                        / "processed_arrays.npz"
                    ),
                }
                if checkpoints.valid(name, signature, [result_path]):
                    logger.info(
                        "%s checkpoint valid; skipping.", name
                    )
                else:
                    logger.info("Starting %s", name)
                    indices = rng.choice(
                        len(data.X_test),
                        size=batch_size,
                        replace=False,
                    )
                    frame = _benchmark_combination(
                        config,
                        model,
                        context_profile,
                        data.X_test[indices],
                        batch_size,
                        logger,
                    )
                    frame.to_csv(result_path, index=False)
                    checkpoints.mark(
                        name,
                        signature,
                        [result_path],
                    )
                generated.append(result_path)

    combined = pd.concat(
        [pd.read_csv(path) for path in generated],
        ignore_index=True,
    )
    combined_path = output / f"{family}_packing_all.csv"
    combined.to_csv(combined_path, index=False)
    return {
        "status": "completed",
        "combined": str(combined_path),
        "combinations": len(generated),
    }



# =====================================================================
# EMBEDDED MODULE: report.py
# =====================================================================
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats



def _ci(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean = float(np.mean(values)) if n else float("nan")
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    half = (
        float(stats.t.ppf(0.975, n - 1) * std / math.sqrt(n))
        if n > 1 else 0.0
    )
    return mean, std, mean - half, mean + half


def _packing_summary(frame):
    expected_columns = [
        "model_id",
        "context_id",
        "batch_size",
        "repeats",
        "mean_logit_mae",
        "max_logit_max_abs_error",
        "mean_input_ciphertext_bytes",
        "mean_output_ciphertext_bytes",
        "mean_input_bytes_per_flow",
        "mean_output_bytes_per_flow",
        "peak_rss_delta_bytes",
        "total_seconds_mean",
        "total_seconds_std",
        "total_seconds_ci95_low",
        "total_seconds_ci95_high",
        "throughput_flows_per_second_mean",
        "throughput_flows_per_second_std",
        "throughput_flows_per_second_ci95_low",
        "throughput_flows_per_second_ci95_high",
        "encrypt_evaluate_seconds_mean",
        "encrypt_evaluate_seconds_std",
        "encrypt_evaluate_seconds_ci95_low",
        "encrypt_evaluate_seconds_ci95_high",
        "decrypt_seconds_mean",
        "decrypt_seconds_std",
        "decrypt_seconds_ci95_low",
        "decrypt_seconds_ci95_high",
    ]
    rows = []
    success = frame[frame["success"].eq(True)].copy()
    for keys, group in success.groupby(
        ["model_id", "context_id", "batch_size"]
    ):
        model_id, context_id, batch_size = keys
        row = {
            "model_id": model_id,
            "context_id": context_id,
            "batch_size": batch_size,
            "repeats": len(group),
            "mean_logit_mae": float(group["logit_mae"].mean()),
            "max_logit_max_abs_error": float(
                group["logit_max_abs_error"].max()
            ),
            "mean_input_ciphertext_bytes": float(
                group["input_ciphertext_bytes"].mean()
            ),
            "mean_output_ciphertext_bytes": float(
                group["output_ciphertext_bytes"].mean()
            ),
            "mean_input_bytes_per_flow": float(
                group["input_bytes_per_flow"].mean()
            ),
            "mean_output_bytes_per_flow": float(
                group["output_bytes_per_flow"].mean()
            ),
            "peak_rss_delta_bytes": int(
                group["peak_rss_delta_bytes_combination"].max()
            ),
        }
        for column in (
            "total_seconds",
            "throughput_flows_per_second",
            "encrypt_evaluate_seconds",
            "decrypt_seconds",
        ):
            mean, std, low, high = _ci(group[column])
            row[f"{column}_mean"] = mean
            row[f"{column}_std"] = std
            row[f"{column}_ci95_low"] = low
            row[f"{column}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows, columns=expected_columns)


def _plot_lines(
    frame,
    model_id,
    y,
    ylabel,
    title,
    path,
    dpi,
):
    subset = frame[frame["model_id"].eq(model_id)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for context_id, group in subset.groupby("context_id"):
        group = group.sort_values("batch_size")
        ax.plot(
            group["batch_size"],
            group[y],
            marker="o",
            label=context_id,
        )
    ax.set_xlabel("Packed flows per ciphertext")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def build_report(config: Phase2BConfig) -> dict[str, Any]:
    tables = config.output_root / "tables"
    figures = config.output_root / "figures"
    statistics = config.output_root / "07_statistics"
    final_profiles = config.output_root / "final_profiles"
    for directory in (tables, figures, statistics, final_profiles):
        directory.mkdir(parents=True, exist_ok=True)

    contexts = pd.read_csv(
        config.output_root
        / "02_context_validation"
        / "context_validation.csv"
    )
    linear_fidelity_raw = pd.read_csv(
        config.output_root
        / "03_linear_fidelity"
        / "linear_fidelity_all.csv"
    )
    square_fidelity_raw = pd.read_csv(
        config.output_root
        / "05_square_fidelity"
        / "square_fidelity_all.csv"
    )
    linear_packing_raw = pd.read_csv(
        config.output_root
        / "04_linear_packing"
        / "linear_packing_all.csv"
    )
    square_packing_raw = pd.read_csv(
        config.output_root
        / "06_square_packing"
        / "square_packing_all.csv"
    )

    linear_fidelity = summarize_fidelity(linear_fidelity_raw)
    square_fidelity = summarize_fidelity(square_fidelity_raw)
    linear_packing = _packing_summary(linear_packing_raw)
    square_packing = _packing_summary(square_packing_raw)

    contexts.to_csv(tables / "context_validation.csv", index=False)
    linear_fidelity.to_csv(
        tables / "linear_fidelity_summary.csv", index=False
    )
    square_fidelity.to_csv(
        tables / "square_fidelity_summary.csv", index=False
    )
    linear_packing.to_csv(
        tables / "linear_packing_summary.csv", index=False
    )
    square_packing.to_csv(
        tables / "square_packing_summary.csv", index=False
    )

    linear_candidates = []
    for _, row in linear_fidelity.iterrows():
        agreements = [
            value
            for key, value in row.items()
            if str(key).startswith("agreement__")
            and pd.notna(value)
        ]
        minimum_agreement = min(agreements) if agreements else 0.0
        linear_candidates.append(
            {
                "model_id": row["model_id"],
                "context_id": row["context_id"],
                "minimum_prediction_agreement": minimum_agreement,
                "logit_mae": row["logit_mae"],
                "accepted": bool(
                    minimum_agreement >= config.linear_agreement_target
                    and row["logit_mae"]
                    <= config.linear_max_logit_mae
                ),
            }
        )
    linear_acceptance = pd.DataFrame(linear_candidates)
    linear_acceptance.to_csv(
        tables / "linear_context_acceptance.csv", index=False
    )

    square_candidates = []
    for _, row in square_fidelity.iterrows():
        agreement = row.get("agreement__max_macro_f1", 0.0)
        square_candidates.append(
            {
                "model_id": row["model_id"],
                "context_id": row["context_id"],
                "prediction_agreement": agreement,
                "logit_mae": row["logit_mae"],
                "accepted": bool(
                    agreement >= config.square_agreement_target
                    and row["logit_mae"]
                    <= config.square_max_logit_mae
                ),
            }
        )
    square_acceptance = pd.DataFrame(square_candidates)
    square_acceptance.to_csv(
        tables / "square_context_acceptance.csv", index=False
    )

    def choose_best(model_id, acceptance, packing):
        if (
            acceptance.empty
            or packing.empty
            or "model_id" not in acceptance.columns
            or "model_id" not in packing.columns
        ):
            return None
        accepted = acceptance[
            acceptance["model_id"].eq(model_id)
            & acceptance["accepted"].eq(True)
        ]
        if accepted.empty:
            return None
        candidates = packing[
            packing["model_id"].eq(model_id)
            & packing["context_id"].isin(
                accepted["context_id"]
            )
        ]
        if candidates.empty:
            return None
        target_batch = (
            32 if model_id in {"L24", "L32"} else 4
        )
        candidates = candidates.assign(
            batch_distance=(
                candidates["batch_size"] - target_batch
            ).abs()
        ).sort_values(
            [
                "batch_distance",
                "total_seconds_mean",
                "mean_logit_mae",
            ]
        )
        return candidates.iloc[0].to_dict()

    best_l24 = choose_best(
        "L24", linear_acceptance, linear_packing
    )
    best_l32 = choose_best(
        "L32", linear_acceptance, linear_packing
    )
    best_s16 = choose_best(
        "S16", square_acceptance, square_packing
    )

    selections = {
        "L24": best_l24,
        "L32": best_l32,
        "S16": best_s16,
        "note": (
            "S16 remains an experimental feasibility baseline because "
            "its plaintext classification performance was below L24/L32."
        ),
    }
    atomic_json_dump(
        selections,
        final_profiles / "selected_ckks_profiles.json",
    )

    for model_id in ("L24", "L32"):
        _plot_lines(
            linear_packing,
            model_id,
            "total_seconds_mean",
            "Mean total seconds",
            f"{model_id}: Packed CKKS latency",
            figures / f"{model_id}_latency_vs_batch.png",
            config.figure_dpi,
        )
        _plot_lines(
            linear_packing,
            model_id,
            "throughput_flows_per_second_mean",
            "Flows per second",
            f"{model_id}: Packed CKKS throughput",
            figures / f"{model_id}_throughput_vs_batch.png",
            config.figure_dpi,
        )
        _plot_lines(
            linear_packing,
            model_id,
            "mean_input_bytes_per_flow",
            "Input ciphertext bytes per flow",
            f"{model_id}: Communication amortization",
            figures / f"{model_id}_bytes_per_flow.png",
            config.figure_dpi,
        )

    if not square_packing.empty:
        _plot_lines(
            square_packing,
            "S16",
            "total_seconds_mean",
            "Mean total seconds",
            "S16 square MLP: Packed CKKS latency",
            figures / "S16_latency_vs_batch.png",
            config.figure_dpi,
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    plot = linear_fidelity.copy()
    labels = (
        plot["model_id"].astype(str)
        + "\n"
        + plot["context_id"].astype(str)
    )
    ax.bar(labels, plot["logit_mae"])
    ax.set_yscale("log")
    ax.set_ylabel("Logit MAE (log scale)")
    ax.set_title("Linear CKKS plaintext-versus-encrypted error")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(
        figures / "linear_fidelity_logit_mae.png",
        dpi=config.figure_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)

    linear_ready = best_l24 is not None and best_l32 is not None
    square_ready = best_s16 is not None
    if linear_ready and square_ready:
        status = "READY_FOR_PHASE2C"
    elif linear_ready:
        status = "READY_FOR_PHASE2C_LINEAR_ONLY"
    else:
        status = "CHECK_REQUIRED"

    gate = {
        "status": status,
        "preset": config.preset,
        "linear_profiles_ready": linear_ready,
        "square_feasibility_profile_ready": square_ready,
        "selected_profiles": selections,
        "acceptance_targets": {
            "linear_prediction_agreement": (
                config.linear_agreement_target
            ),
            "square_prediction_agreement": (
                config.square_agreement_target
            ),
            "linear_max_logit_mae": (
                config.linear_max_logit_mae
            ),
            "square_max_logit_mae": (
                config.square_max_logit_mae
            ),
        },
        "next_phase": [
            "Implement the load- and threat-aware adaptive controller.",
            "Use the selected fixed CKKS contexts as immutable profiles.",
            "Compare static and adaptive profile policies.",
            "Retain S16 only if its utility and encrypted overhead justify escalation.",
        ],
    }
    atomic_json_dump(gate, config.output_root / "phase2b_gate.json")
    return gate



# =====================================================================
# EMBEDDED MODULE: runner.py
# =====================================================================
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import scipy
import psutil
import tenseal



class Phase2BRunner:
    STAGES = (
        "profile_freeze",
        "context_validation",
        "linear_fidelity",
        "linear_packing",
        "square_fidelity",
        "square_packing",
        "report",
    )

    def __init__(
        self,
        config: Phase2BConfig,
        force_section: str | None = None,
        force_all: bool = False,
        stop_after: str | None = None,
    ):
        self.config = config
        self.force_section = force_section
        self.force_all = force_all
        self.stop_after = stop_after
        self._create_directories()
        self.checkpoints = CheckpointManager(
            config.output_root / "checkpoints"
        )
        self.logger = self._logger()

    def _create_directories(self):
        for relative in (
            "checkpoints",
            "logs",
            "manifests",
            "01_profiles",
            "02_context_validation",
            "03_linear_fidelity",
            "04_linear_packing",
            "05_square_fidelity",
            "06_square_packing",
            "07_statistics",
            "tables",
            "figures",
            "final_profiles",
        ):
            (self.config.output_root / relative).mkdir(
                parents=True, exist_ok=True
            )

    def _logger(self):
        logger = logging.getLogger("phase2b")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        logger.addHandler(stream)
        file_handler = logging.FileHandler(
            self.config.output_root / "logs" / "phase2b.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    def _validate_inputs(self):
        required = [
            self.config.phase1_root
            / "shared"
            / "processed_arrays.npz",
            self.config.phase1_root
            / "04_linear"
            / "linear_feature_sweep.csv",
            self.config.phase1_root
            / "04_linear"
            / "linear_models.joblib",
            self.config.phase1_root
            / "06_export"
            / "best_square_mlp_export.npz",
            self.config.phase1_root
            / "Phase2_CKKS"
            / "phase2a_gate.json",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing required artifacts:\n" + "\n".join(missing)
            )

    def run(self) -> dict[str, Any]:
        self._validate_inputs()
        if self.force_all:
            self.checkpoints.invalidate_all()
        elif self.force_section:
            self.checkpoints.invalidate_prefix(self.force_section)

        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "psutil": psutil.__version__,
            "tenseal": getattr(tenseal, "__version__", "unknown"),
            "config": self.config.as_dict(),
            "security_note": (
                "Contexts are created using TenSEAL/Microsoft SEAL's "
                "default security validation. Secret keys are ephemeral "
                "and are not written to the results directory."
            ),
        }
        atomic_json_dump(
            environment,
            self.config.output_root
            / "manifests"
            / "environment.json",
        )

        started = time.time()
        completed = {}

        completed["profile_freeze"] = run_profile_freeze(
            self.config, self.checkpoints, self.logger
        )
        if self.stop_after == "profile_freeze":
            return completed

        completed["context_validation"] = run_context_validation(
            self.config, self.checkpoints, self.logger
        )
        if self.stop_after == "context_validation":
            return completed

        completed["linear_fidelity"] = run_fidelity_stage(
            self.config, self.checkpoints, self.logger, "linear"
        )
        if self.stop_after == "linear_fidelity":
            return completed

        completed["linear_packing"] = run_packing_stage(
            self.config, self.checkpoints, self.logger, "linear"
        )
        if self.stop_after == "linear_packing":
            return completed

        completed["square_fidelity"] = run_fidelity_stage(
            self.config, self.checkpoints, self.logger, "square"
        )
        if self.stop_after == "square_fidelity":
            return completed

        completed["square_packing"] = run_packing_stage(
            self.config, self.checkpoints, self.logger, "square"
        )
        if self.stop_after == "square_packing":
            return completed

        completed["report"] = build_report(self.config)

        run_summary = {
            "started_at_unix": started,
            "finished_at_unix": time.time(),
            "preset": self.config.preset,
            "completed": completed,
            "gate": str(
                self.config.output_root / "phase2b_gate.json"
            ),
        }
        atomic_json_dump(
            run_summary,
            self.config.output_root
            / "manifests"
            / "run_summary.json",
        )
        build_file_manifest(
            self.config.output_root,
            self.config.output_root
            / "manifests"
            / "generated_files_manifest.json",
        )
        self.logger.info(
            "Phase 2B finished: %s",
            completed["report"]["status"],
        )
        return run_summary



# =====================================================================
# COMMAND-LINE ENTRY POINT
# =====================================================================

PHASE2B_STAGES = [
    "profile_freeze",
    "context_validation",
    "linear_fidelity",
    "linear_packing",
    "square_fidelity",
    "square_packing",
    "report",
]


def maybe_mount_drive() -> None:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except Exception as exc:
        print(f"[runner] Drive mount skipped or unavailable: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Single-file Colab runner for Adaptive CKKS InSDN Phase 2B."
        )
    )
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument(
        "--preset",
        choices=["quick", "full"],
        default="quick",
    )
    parser.add_argument("--no-mount-drive", action="store_true")
    parser.add_argument(
        "--stop-after",
        choices=PHASE2B_STAGES,
        default=None,
    )
    parser.add_argument("--force-section", default=None)
    parser.add_argument("--force-all", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fidelity-samples", type=int, default=None)
    parser.add_argument("--benchmark-repeats", type=int, default=None)
    args = parser.parse_args()

    repair_working_directory()

    if not args.no_mount_drive:
        maybe_mount_drive()
        repair_working_directory()

    phase1_root = Path(args.phase1_root).expanduser().resolve()
    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else phase1_root / "Phase2_CKKS" / "Phase2B"
    )

    config = Phase2BConfig.for_preset(
        phase1_root=phase1_root,
        output_root=output_root,
        preset=args.preset,
        seed=args.seed,
        fidelity_samples=args.fidelity_samples,
        benchmark_repeats=args.benchmark_repeats,
    )

    result = Phase2BRunner(
        config=config,
        force_section=args.force_section,
        force_all=args.force_all,
        stop_after=args.stop_after,
    ).run()

    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
