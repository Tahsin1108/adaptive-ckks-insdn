#!/usr/bin/env python3
from __future__ import annotations

# =====================================================================
# Adaptive CKKS InSDN — Phase 2C Adaptive Controller Evaluation
# =====================================================================
# Single-file Google Colab runner. No ZIP extraction is required.
#
# This phase performs measured workload replay. It combines:
#
#   • Actual InSDN test flows, labels, attack families, and model logits
#   • Frozen L24/L32 thresholds from Phase 1
#   • Raw CKKS signed-error samples from Phase 2B Targeted
#   • Raw measured CKKS latency and ciphertext-size samples
#   • Synthetic, explicitly labelled workload arrival scenarios
#
# It compares fixed and adaptive policies under paired scenario traces.
# The simulation measures complete arrival-to-decision latency, including:
#
#   queue-fill delay + inference-server waiting + measured CKKS service time
#
# This is not a substitute for the later Mininet/Ryu end-to-end experiment.
# It is the controller-design and workload-replay phase that precedes it.
#
# Secret keys are not used or stored in this phase.
# =====================================================================

import argparse
import collections
import dataclasses
import hashlib
import heapq
import importlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
import zipfile

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


# =====================================================================
# RUNTIME REPAIR AND DEPENDENCY INSTALLATION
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
            "rerun the script:\n"
            "  !pip install numpy pandas scikit-learn matplotlib "
            "joblib scipy\n"
            f"Active Python: {sys.version}"
        ) from exc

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
import scipy
import sklearn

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
# CONSTANTS AND POLICY DEFINITIONS
# =====================================================================

POLICIES = (
    "STATIC_L32_STRICT_DIRECT",
    "STATIC_L32_HIGH_S40_DIRECT",
    "STATIC_L32_HIGH_S35_DIRECT",
    "STATIC_L24_BALANCED_DIRECT",
    "STATIC_L32_STRICT_BATCH8",
    "STATIC_L32_STRICT_BATCH32",
    "ADAPTIVE_FULL_DUAL_CONTEXT",
    "ADAPTIVE_SINGLE_CONTEXT",
    "ADAPTIVE_NO_HYSTERESIS",
    "ADAPTIVE_NO_PACKING",
    "ADAPTIVE_FIXED_THRESHOLD",
)

ADAPTIVE_POLICIES = {
    "ADAPTIVE_FULL_DUAL_CONTEXT",
    "ADAPTIVE_SINGLE_CONTEXT",
    "ADAPTIVE_NO_HYSTERESIS",
    "ADAPTIVE_NO_PACKING",
    "ADAPTIVE_FIXED_THRESHOLD",
}

REPRESENTATIVE_DETAIL_POLICIES = {
    "STATIC_L32_STRICT_DIRECT",
    "STATIC_L32_HIGH_S40_DIRECT",
    "STATIC_L24_BALANCED_DIRECT",
    "ADAPTIVE_FULL_DUAL_CONTEXT",
    "ADAPTIVE_SINGLE_CONTEXT",
}

EVENT_PRIORITY = {
    "COMPLETE": 0,
    "BATCH_TIMEOUT": 1,
    "TICK": 2,
    "ARRIVAL": 3,
}


# =====================================================================
# DATA CLASSES
# =====================================================================

@dataclass(frozen=True)
class ScenarioSegment:
    name: str
    duration_seconds: float
    arrival_rate_per_second: float
    attack_probability: float
    telemetry_missing_probability: float
    communication_pressure: float
    urgent_probability: float
    urgent_deadline_seconds: float
    relaxed_deadline_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScenarioDefinition:
    scenario_id: str
    description: str
    segments: tuple[ScenarioSegment, ...]

    @property
    def duration_seconds(self) -> float:
        return float(sum(segment.duration_seconds for segment in self.segments))

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "duration_seconds": self.duration_seconds,
            "segments": [segment.as_dict() for segment in self.segments],
        }


@dataclass(frozen=True)
class ControllerConfig:
    tick_seconds: float = 1.0
    arrival_window_seconds: float = 3.0
    threat_window_seconds: float = 5.0
    latency_window_seconds: float = 5.0
    threat_enter_rate: float = 0.12
    threat_exit_rate: float = 0.06
    confirmations_required: int = 2
    minimum_dwell_seconds: float = 3.0
    batch8_pressure_enter: float = 0.65
    batch32_pressure_enter: float = 0.90
    batch8_max_arrival_rate: float = 3.0
    batch32_max_arrival_rate: float = 2.0
    batch8_min_deadline_seconds: float = 6.0
    batch32_min_deadline_seconds: float = 20.0
    batch8_max_wait_seconds: float = 1.0
    batch32_max_wait_seconds: float = 4.0
    backlog_direct_threshold_seconds: float = 0.50
    recent_urgent_ratio_for_direct: float = 0.20

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Phase2CConfig:
    phase1_root: Path
    output_root: Path
    preset: str
    seeds: tuple[int, ...]
    scenario_ids: tuple[str, ...]
    policies: tuple[str, ...]
    save_all_details: bool
    figure_dpi: int = 1200
    controller: ControllerConfig = ControllerConfig()

    def as_dict(self) -> dict[str, Any]:
        return {
            "phase1_root": str(self.phase1_root),
            "output_root": str(self.output_root),
            "preset": self.preset,
            "seeds": list(self.seeds),
            "scenario_ids": list(self.scenario_ids),
            "policies": list(self.policies),
            "save_all_details": self.save_all_details,
            "figure_dpi": self.figure_dpi,
            "controller": self.controller.as_dict(),
        }


@dataclass
class FrozenLinearModel:
    model_id: str
    source_model_key: str
    feature_count: int
    weights: np.ndarray
    bias: float
    probability_thresholds: dict[str, float]
    logit_thresholds: dict[str, float]
    test_logits: np.ndarray


@dataclass
class ExperimentData:
    X_test: np.ndarray
    y_test: np.ndarray
    family_test: np.ndarray
    L24: FrozenLinearModel
    L32: FrozenLinearModel
    performance_raw: pd.DataFrame
    fidelity_raw: pd.DataFrame
    final_profiles: dict[str, Any]
    phase2b_gate: dict[str, Any]


@dataclass(frozen=True)
class ExecutionProfile:
    profile_id: str
    model_id: str
    context_id: str
    threshold_policy: str
    kernel: str
    batch_size: int


@dataclass
class ControllerState:
    threat_mode: str = "STRICT"
    kernel_mode: str = "DIRECT"
    state_since: float = 0.0
    candidate_state: tuple[str, str] | None = None
    candidate_confirmations: int = 0
    switches: int = 0


# =====================================================================
# SCENARIO DEFINITIONS
# =====================================================================

SCENARIOS = {
    "steady_normal": ScenarioDefinition(
        scenario_id="steady_normal",
        description=(
            "Moderate stable load with low attack prevalence and almost "
            "complete telemetry."
        ),
        segments=(
            ScenarioSegment(
                name="steady",
                duration_seconds=60.0,
                arrival_rate_per_second=20.0,
                attack_probability=0.05,
                telemetry_missing_probability=0.02,
                communication_pressure=0.10,
                urgent_probability=0.60,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
        ),
    ),
    "threat_burst": ScenarioDefinition(
        scenario_id="threat_burst",
        description=(
            "Low-threat baseline followed by a high-attack burst and "
            "post-burst recovery."
        ),
        segments=(
            ScenarioSegment(
                name="baseline",
                duration_seconds=25.0,
                arrival_rate_per_second=20.0,
                attack_probability=0.03,
                telemetry_missing_probability=0.02,
                communication_pressure=0.15,
                urgent_probability=0.60,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
            ScenarioSegment(
                name="attack_burst",
                duration_seconds=20.0,
                arrival_rate_per_second=40.0,
                attack_probability=0.50,
                telemetry_missing_probability=0.03,
                communication_pressure=0.25,
                urgent_probability=0.85,
                urgent_deadline_seconds=0.25,
                relaxed_deadline_seconds=1.0,
            ),
            ScenarioSegment(
                name="recovery",
                duration_seconds=25.0,
                arrival_rate_per_second=20.0,
                attack_probability=0.08,
                telemetry_missing_probability=0.02,
                communication_pressure=0.15,
                urgent_probability=0.65,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
        ),
    ),
    "overload": ScenarioDefinition(
        scenario_id="overload",
        description=(
            "A load surge that temporarily exceeds measured direct L32 "
            "inference capacity."
        ),
        segments=(
            ScenarioSegment(
                name="baseline",
                duration_seconds=20.0,
                arrival_rate_per_second=25.0,
                attack_probability=0.05,
                telemetry_missing_probability=0.02,
                communication_pressure=0.10,
                urgent_probability=0.65,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
            ScenarioSegment(
                name="overload",
                duration_seconds=25.0,
                arrival_rate_per_second=90.0,
                attack_probability=0.12,
                telemetry_missing_probability=0.03,
                communication_pressure=0.20,
                urgent_probability=0.70,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
            ScenarioSegment(
                name="recovery",
                duration_seconds=25.0,
                arrival_rate_per_second=35.0,
                attack_probability=0.06,
                telemetry_missing_probability=0.02,
                communication_pressure=0.10,
                urgent_probability=0.65,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
        ),
    ),
    "communication_pressure": ScenarioDefinition(
        scenario_id="communication_pressure",
        description=(
            "Low arrival rate and relaxed deadlines during a bandwidth-"
            "constrained interval where packing may be useful."
        ),
        segments=(
            ScenarioSegment(
                name="baseline",
                duration_seconds=15.0,
                arrival_rate_per_second=4.0,
                attack_probability=0.03,
                telemetry_missing_probability=0.02,
                communication_pressure=0.20,
                urgent_probability=0.20,
                urgent_deadline_seconds=0.50,
                relaxed_deadline_seconds=8.0,
            ),
            ScenarioSegment(
                name="bandwidth_constrained",
                duration_seconds=50.0,
                arrival_rate_per_second=1.8,
                attack_probability=0.03,
                telemetry_missing_probability=0.02,
                communication_pressure=0.96,
                urgent_probability=0.03,
                urgent_deadline_seconds=0.50,
                relaxed_deadline_seconds=30.0,
            ),
            ScenarioSegment(
                name="recovery",
                duration_seconds=15.0,
                arrival_rate_per_second=4.0,
                attack_probability=0.03,
                telemetry_missing_probability=0.02,
                communication_pressure=0.20,
                urgent_probability=0.20,
                urgent_deadline_seconds=0.50,
                relaxed_deadline_seconds=8.0,
            ),
        ),
    ),
    "telemetry_loss": ScenarioDefinition(
        scenario_id="telemetry_loss",
        description=(
            "A temporary feature-availability disruption requiring the "
            "24-feature fallback."
        ),
        segments=(
            ScenarioSegment(
                name="baseline",
                duration_seconds=20.0,
                arrival_rate_per_second=20.0,
                attack_probability=0.07,
                telemetry_missing_probability=0.02,
                communication_pressure=0.10,
                urgent_probability=0.60,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
            ScenarioSegment(
                name="telemetry_disruption",
                duration_seconds=35.0,
                arrival_rate_per_second=20.0,
                attack_probability=0.10,
                telemetry_missing_probability=0.45,
                communication_pressure=0.20,
                urgent_probability=0.65,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
            ScenarioSegment(
                name="recovery",
                duration_seconds=20.0,
                arrival_rate_per_second=20.0,
                attack_probability=0.07,
                telemetry_missing_probability=0.03,
                communication_pressure=0.10,
                urgent_probability=0.60,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
        ),
    ),
    "mixed": ScenarioDefinition(
        scenario_id="mixed",
        description=(
            "Combined communication pressure, attack burst, telemetry "
            "loss, and recovery."
        ),
        segments=(
            ScenarioSegment(
                name="normal",
                duration_seconds=20.0,
                arrival_rate_per_second=18.0,
                attack_probability=0.04,
                telemetry_missing_probability=0.02,
                communication_pressure=0.10,
                urgent_probability=0.55,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
            ScenarioSegment(
                name="communication_pressure",
                duration_seconds=25.0,
                arrival_rate_per_second=1.8,
                attack_probability=0.03,
                telemetry_missing_probability=0.02,
                communication_pressure=0.95,
                urgent_probability=0.03,
                urgent_deadline_seconds=0.50,
                relaxed_deadline_seconds=30.0,
            ),
            ScenarioSegment(
                name="threat_burst",
                duration_seconds=20.0,
                arrival_rate_per_second=45.0,
                attack_probability=0.55,
                telemetry_missing_probability=0.04,
                communication_pressure=0.25,
                urgent_probability=0.85,
                urgent_deadline_seconds=0.25,
                relaxed_deadline_seconds=1.0,
            ),
            ScenarioSegment(
                name="telemetry_loss",
                duration_seconds=25.0,
                arrival_rate_per_second=20.0,
                attack_probability=0.10,
                telemetry_missing_probability=0.40,
                communication_pressure=0.20,
                urgent_probability=0.65,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
            ScenarioSegment(
                name="recovery",
                duration_seconds=20.0,
                arrival_rate_per_second=18.0,
                attack_probability=0.05,
                telemetry_missing_probability=0.03,
                communication_pressure=0.10,
                urgent_probability=0.55,
                urgent_deadline_seconds=0.30,
                relaxed_deadline_seconds=2.0,
            ),
        ),
    ),
}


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
            sanitize_json(obj),
            handle,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    os.replace(temporary, path)


def sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): sanitize_json(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return sanitize_json(value.tolist())
    return value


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
# METRIC AND MODEL HELPERS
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
    return float(np.quantile(normal_scores, 1.0 - target_fpr))


def choose_linear_model(
    sweep: pd.DataFrame,
    registry: dict[str, Any],
    feature_count: int,
) -> tuple[str, Any]:
    candidates = (
        sweep[sweep["feature_count"].eq(feature_count)]
        .sort_values(
            ["val_macro_f1", "val_fpr", "val_pr_auc", "seed"],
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
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_val: np.ndarray,
) -> FrozenLinearModel:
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
        weights=model.coef_.reshape(-1).astype(np.float64),
        bias=float(model.intercept_.reshape(-1)[0]),
        probability_thresholds=probability_thresholds,
        logit_thresholds={
            name: probability_to_logit(value)
            for name, value in probability_thresholds.items()
        },
        test_logits=test_logits,
    )


def load_experiment_data(phase1_root: Path) -> ExperimentData:
    arrays = np.load(
        phase1_root / "shared" / "processed_arrays.npz",
        allow_pickle=True,
    )
    X_val = arrays["X_val"]
    X_test = arrays["X_test"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]
    family_test = arrays["family_test"].astype(str)

    sweep = pd.read_csv(
        phase1_root / "04_linear" / "linear_feature_sweep.csv"
    )
    registry = joblib.load(
        phase1_root / "04_linear" / "linear_models.joblib"
    )

    key24, model24 = choose_linear_model(sweep, registry, 24)
    key32, model32 = choose_linear_model(sweep, registry, 32)

    targeted_root = (
        phase1_root
        / "Phase2_CKKS"
        / "Phase2B_Targeted"
    )

    phase2b_gate = json.loads(
        (targeted_root / "phase2b_targeted_gate.json").read_text(
            encoding="utf-8"
        )
    )
    if phase2b_gate.get("status") != "READY_FOR_PHASE2C_LINEAR":
        raise RuntimeError(
            "Phase 2B Targeted gate is not READY_FOR_PHASE2C_LINEAR."
        )

    return ExperimentData(
        X_test=X_test,
        y_test=y_test.astype(np.int8),
        family_test=family_test,
        L24=freeze_linear_model(
            "L24",
            key24,
            model24,
            24,
            X_val,
            X_test,
            y_val,
        ),
        L32=freeze_linear_model(
            "L32",
            key32,
            model32,
            32,
            X_val,
            X_test,
            y_val,
        ),
        performance_raw=pd.read_csv(
            targeted_root
            / "04_performance"
            / "performance_all.csv"
        ),
        fidelity_raw=pd.read_csv(
            targeted_root
            / "03_fidelity"
            / "fidelity_all.csv"
        ),
        final_profiles=json.loads(
            (
                targeted_root
                / "final_profiles"
                / "final_linear_profiles.json"
            ).read_text(encoding="utf-8")
        ),
        phase2b_gate=phase2b_gate,
    )


def model_by_id(
    data: ExperimentData,
    model_id: str,
) -> FrozenLinearModel:
    if model_id == "L24":
        return data.L24
    if model_id == "L32":
        return data.L32
    raise ValueError(f"Unknown model_id: {model_id}")


# =====================================================================
# TRACE GENERATION
# =====================================================================

def generate_trace(
    scenario: ScenarioDefinition,
    seed: int,
    data: ExperimentData,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    normal_pool = np.flatnonzero(data.y_test == 0)
    attack_pool = np.flatnonzero(data.y_test == 1)

    rows = []
    flow_id = 0
    segment_start = 0.0

    for segment_index, segment in enumerate(scenario.segments):
        local_time = 0.0

        while True:
            local_time += float(
                rng.exponential(
                    1.0 / segment.arrival_rate_per_second
                )
            )
            if local_time >= segment.duration_seconds:
                break

            arrival_time = segment_start + local_time
            is_attack = bool(
                rng.random() < segment.attack_probability
            )

            pool = attack_pool if is_attack else normal_pool
            test_index = int(rng.choice(pool))
            telemetry_full = bool(
                rng.random()
                >= segment.telemetry_missing_probability
            )
            urgent = bool(
                rng.random() < segment.urgent_probability
            )

            base_deadline = (
                segment.urgent_deadline_seconds
                if urgent
                else segment.relaxed_deadline_seconds
            )
            deadline = float(
                base_deadline
                * rng.uniform(0.85, 1.15)
            )
            communication_pressure = float(
                np.clip(
                    segment.communication_pressure
                    + rng.normal(0.0, 0.02),
                    0.0,
                    1.0,
                )
            )

            rows.append(
                {
                    "flow_id": flow_id,
                    "arrival_time": arrival_time,
                    "scenario_id": scenario.scenario_id,
                    "segment_index": segment_index,
                    "segment_name": segment.name,
                    "test_index": test_index,
                    "true_label": int(data.y_test[test_index]),
                    "attack_family": str(
                        data.family_test[test_index]
                    ),
                    "telemetry_full": telemetry_full,
                    "urgent": urgent,
                    "deadline_seconds": deadline,
                    "communication_pressure": communication_pressure,
                }
            )
            flow_id += 1

        segment_start += segment.duration_seconds

    frame = pd.DataFrame(rows).sort_values(
        ["arrival_time", "flow_id"]
    ).reset_index(drop=True)
    return frame


# =====================================================================
# EMPIRICAL CKKS SAMPLERS
# =====================================================================

class EmpiricalSampler:
    def __init__(
        self,
        data: ExperimentData,
        seed: int,
    ):
        self.data = data
        self.rng = np.random.default_rng(seed)

    def sample_error(
        self,
        model_id: str,
        context_id: str,
        count: int,
    ) -> np.ndarray:
        group = self.data.fidelity_raw[
            self.data.fidelity_raw["model_id"].eq(model_id)
            & self.data.fidelity_raw["context_id"].eq(context_id)
            & self.data.fidelity_raw["success"].eq(True)
        ]

        values = group["signed_error"].dropna().to_numpy(
            dtype=np.float64
        )
        if len(values) == 0:
            raise RuntimeError(
                f"No fidelity errors for {model_id}/{context_id}."
            )

        return self.rng.choice(
            values,
            size=count,
            replace=True,
        )

    def sample_performance(
        self,
        profile: ExecutionProfile,
    ) -> dict[str, float]:
        group = self.data.performance_raw[
            self.data.performance_raw["model_id"].eq(
                profile.model_id
            )
            & self.data.performance_raw["context_id"].eq(
                profile.context_id
            )
            & self.data.performance_raw["kernel"].eq(
                profile.kernel
            )
            & self.data.performance_raw["batch_size"].eq(
                profile.batch_size
            )
            & self.data.performance_raw["success"].eq(True)
        ]

        if group.empty:
            raise RuntimeError(
                "Missing measured performance distribution for "
                f"{profile}."
            )

        row = group.iloc[
            int(self.rng.integers(len(group)))
        ]

        return {
            "service_seconds": float(row["total_seconds"]),
            "input_ciphertext_bytes": float(
                row["input_ciphertext_bytes"]
            ),
            "output_ciphertext_bytes": float(
                row["output_ciphertext_bytes"]
            ),
        }


# =====================================================================
# ADAPTIVE CONTROLLER
# =====================================================================

class AdaptiveController:
    def __init__(
        self,
        policy: str,
        config: ControllerConfig,
    ):
        self.policy = policy
        self.config = config
        self.state = ControllerState()
        self.timeline: list[dict[str, Any]] = []

    @property
    def uses_hysteresis(self) -> bool:
        return self.policy != "ADAPTIVE_NO_HYSTERESIS"

    @property
    def allows_packing(self) -> bool:
        return self.policy not in {
            "ADAPTIVE_NO_PACKING",
        }

    @property
    def fixed_threshold(self) -> bool:
        return self.policy == "ADAPTIVE_FIXED_THRESHOLD"

    @property
    def single_context(self) -> bool:
        return self.policy == "ADAPTIVE_SINGLE_CONTEXT"

    def desired_state(
        self,
        now: float,
        observed_attack_rate: float,
        observed_arrival_rate: float,
        communication_pressure: float,
        recent_urgent_ratio: float,
        server_backlog_seconds: float,
    ) -> tuple[str, str]:
        if self.fixed_threshold:
            threat_mode = "STRICT"
        else:
            if self.state.threat_mode == "STRICT":
                threat_mode = (
                    "HIGH_RECALL"
                    if observed_attack_rate
                    >= self.config.threat_enter_rate
                    else "STRICT"
                )
            else:
                threat_mode = (
                    "STRICT"
                    if observed_attack_rate
                    <= self.config.threat_exit_rate
                    else "HIGH_RECALL"
                )

        kernel_mode = "DIRECT"

        if (
            self.allows_packing
            and threat_mode == "STRICT"
            and server_backlog_seconds
            <= self.config.backlog_direct_threshold_seconds
            and recent_urgent_ratio
            <= self.config.recent_urgent_ratio_for_direct
        ):
            if (
                communication_pressure
                >= self.config.batch32_pressure_enter
                and observed_arrival_rate
                <= self.config.batch32_max_arrival_rate
            ):
                kernel_mode = "BATCH32"
            elif (
                communication_pressure
                >= self.config.batch8_pressure_enter
                and observed_arrival_rate
                <= self.config.batch8_max_arrival_rate
            ):
                kernel_mode = "BATCH8"

        return threat_mode, kernel_mode

    def update(
        self,
        now: float,
        observed_attack_rate: float,
        observed_arrival_rate: float,
        communication_pressure: float,
        recent_urgent_ratio: float,
        server_backlog_seconds: float,
    ) -> None:
        desired = self.desired_state(
            now=now,
            observed_attack_rate=observed_attack_rate,
            observed_arrival_rate=observed_arrival_rate,
            communication_pressure=communication_pressure,
            recent_urgent_ratio=recent_urgent_ratio,
            server_backlog_seconds=server_backlog_seconds,
        )
        current = (
            self.state.threat_mode,
            self.state.kernel_mode,
        )

        changed = False

        if desired == current:
            self.state.candidate_state = None
            self.state.candidate_confirmations = 0
        elif not self.uses_hysteresis:
            self.state.threat_mode, self.state.kernel_mode = desired
            self.state.state_since = now
            self.state.switches += 1
            changed = True
        else:
            dwell_ok = (
                now - self.state.state_since
                >= self.config.minimum_dwell_seconds
            )

            if self.state.candidate_state == desired:
                self.state.candidate_confirmations += 1
            else:
                self.state.candidate_state = desired
                self.state.candidate_confirmations = 1

            if (
                dwell_ok
                and self.state.candidate_confirmations
                >= self.config.confirmations_required
            ):
                self.state.threat_mode, self.state.kernel_mode = desired
                self.state.state_since = now
                self.state.switches += 1
                self.state.candidate_state = None
                self.state.candidate_confirmations = 0
                changed = True

        self.timeline.append(
            {
                "time": now,
                "policy": self.policy,
                "threat_mode": self.state.threat_mode,
                "kernel_mode": self.state.kernel_mode,
                "desired_threat_mode": desired[0],
                "desired_kernel_mode": desired[1],
                "observed_attack_rate": observed_attack_rate,
                "observed_arrival_rate": observed_arrival_rate,
                "communication_pressure": communication_pressure,
                "recent_urgent_ratio": recent_urgent_ratio,
                "server_backlog_seconds": server_backlog_seconds,
                "state_changed": changed,
                "switches": self.state.switches,
            }
        )


# =====================================================================
# PROFILE SELECTION
# =====================================================================

def profile_for_flow(
    policy: str,
    flow: dict[str, Any],
    controller: AdaptiveController | None,
) -> ExecutionProfile | None:
    telemetry_full = bool(flow["telemetry_full"])

    if policy == "STATIC_L24_BALANCED_DIRECT":
        return ExecutionProfile(
            profile_id="L24_BALANCED",
            model_id="L24",
            context_id="lin8192_s35_compact",
            threshold_policy="target_fpr_2pct",
            kernel="direct_dot",
            batch_size=1,
        )

    if policy.startswith("STATIC_L32") and not telemetry_full:
        return None

    if policy == "STATIC_L32_STRICT_DIRECT":
        return ExecutionProfile(
            profile_id="L32_STRICT",
            model_id="L32",
            context_id="lin8192_s40_compact",
            threshold_policy="target_fpr_1pct",
            kernel="direct_dot",
            batch_size=1,
        )

    if policy == "STATIC_L32_HIGH_S40_DIRECT":
        return ExecutionProfile(
            profile_id="L32_HIGH_S40",
            model_id="L32",
            context_id="lin8192_s40_compact",
            threshold_policy="target_fpr_2pct",
            kernel="direct_dot",
            batch_size=1,
        )

    if policy == "STATIC_L32_HIGH_S35_DIRECT":
        return ExecutionProfile(
            profile_id="L32_HIGH_S35",
            model_id="L32",
            context_id="lin8192_s35_compact",
            threshold_policy="target_fpr_2pct",
            kernel="direct_dot",
            batch_size=1,
        )

    if policy == "STATIC_L32_STRICT_BATCH8":
        return ExecutionProfile(
            profile_id="L32_STRICT_BATCH8",
            model_id="L32",
            context_id="lin8192_s40_compact",
            threshold_policy="target_fpr_1pct",
            kernel="packed_matmul",
            batch_size=8,
        )

    if policy == "STATIC_L32_STRICT_BATCH32":
        return ExecutionProfile(
            profile_id="L32_STRICT_BATCH32",
            model_id="L32",
            context_id="lin8192_s40_compact",
            threshold_policy="target_fpr_1pct",
            kernel="packed_matmul",
            batch_size=32,
        )

    if controller is None:
        raise RuntimeError(f"Controller required for policy {policy}.")

    # Feature-availability fallback is always direct because the fallback is
    # intended to restore a timely decision rather than maximize packing.
    if not telemetry_full:
        return ExecutionProfile(
            profile_id="L24_TELEMETRY_FALLBACK",
            model_id="L24",
            context_id="lin8192_s35_compact",
            threshold_policy="target_fpr_2pct",
            kernel="direct_dot",
            batch_size=1,
        )

    threat_mode = controller.state.threat_mode
    kernel_mode = controller.state.kernel_mode

    # Urgent flows and high-threat operation always bypass packing.
    if bool(flow["urgent"]) or threat_mode == "HIGH_RECALL":
        kernel_mode = "DIRECT"

    if threat_mode == "STRICT":
        context_id = "lin8192_s40_compact"
        threshold_policy = "target_fpr_1pct"
        profile_id = "L32_STRICT"
    else:
        threshold_policy = "target_fpr_2pct"
        if controller.single_context:
            context_id = "lin8192_s40_compact"
            profile_id = "L32_HIGH_SINGLE_CONTEXT"
        else:
            context_id = "lin8192_s35_compact"
            profile_id = "L32_HIGH_DUAL_CONTEXT"

    if kernel_mode == "BATCH8":
        kernel = "packed_matmul"
        batch_size = 8
    elif kernel_mode == "BATCH32":
        kernel = "packed_matmul"
        batch_size = 32
    else:
        kernel = "direct_dot"
        batch_size = 1

    # Per-flow deadline guard. A flow with insufficient time remaining
    # bypasses a packed mode even when the controller prefers packing.
    if kernel == "packed_matmul":
        minimum_deadline = (
            controller.config.batch8_min_deadline_seconds
            if batch_size == 8
            else controller.config.batch32_min_deadline_seconds
        )
        if float(flow["deadline_seconds"]) < minimum_deadline:
            kernel = "direct_dot"
            batch_size = 1
            profile_id += "_DEADLINE_BYPASS"

    return ExecutionProfile(
        profile_id=profile_id,
        model_id="L32",
        context_id=context_id,
        threshold_policy=threshold_policy,
        kernel=kernel,
        batch_size=batch_size,
    )


# =====================================================================
# EVENT-DRIVEN WORKLOAD REPLAY
# =====================================================================

def event_push(
    heap: list[tuple],
    sequence: list[int],
    event_time: float,
    event_type: str,
    payload: Any,
) -> None:
    sequence[0] += 1
    heapq.heappush(
        heap,
        (
            float(event_time),
            EVENT_PRIORITY[event_type],
            sequence[0],
            event_type,
            payload,
        ),
    )


def replay_policy(
    trace: pd.DataFrame,
    policy: str,
    seed: int,
    data: ExperimentData,
    controller_config: ControllerConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    sampler = EmpiricalSampler(data, seed + 10000)
    controller = (
        AdaptiveController(policy, controller_config)
        if policy in ADAPTIVE_POLICIES
        else None
    )

    event_heap: list[tuple] = []
    sequence = [0]

    for row in trace.to_dict(orient="records"):
        event_push(
            event_heap,
            sequence,
            row["arrival_time"],
            "ARRIVAL",
            row,
        )

    trace_end = float(trace["arrival_time"].max()) if len(trace) else 0.0
    tick = 0.0
    while tick <= trace_end + controller_config.tick_seconds:
        event_push(
            event_heap,
            sequence,
            tick,
            "TICK",
            None,
        )
        tick += controller_config.tick_seconds

    pending_batches: dict[tuple, dict[str, Any]] = {}
    server_available = 0.0
    results: list[dict[str, Any]] = []

    recent_arrivals: collections.deque = collections.deque()
    recent_urgent_arrivals: collections.deque = collections.deque()
    recent_completions: collections.deque = collections.deque()

    last_communication_pressure = 0.0

    def prune_deques(now: float) -> None:
        while (
            recent_arrivals
            and recent_arrivals[0]
            < now - controller_config.arrival_window_seconds
        ):
            recent_arrivals.popleft()

        while (
            recent_urgent_arrivals
            and recent_urgent_arrivals[0][0]
            < now - controller_config.arrival_window_seconds
        ):
            recent_urgent_arrivals.popleft()

        while (
            recent_completions
            and recent_completions[0]["completion_time"]
            < now
            - max(
                controller_config.threat_window_seconds,
                controller_config.latency_window_seconds,
            )
        ):
            recent_completions.popleft()

    def predict_flow(
        flow: dict[str, Any],
        profile: ExecutionProfile,
    ) -> tuple[float, float, int]:
        model = model_by_id(data, profile.model_id)
        test_index = int(flow["test_index"])
        plain_logit = float(model.test_logits[test_index])
        error = float(
            sampler.sample_error(
                profile.model_id,
                profile.context_id,
                1,
            )[0]
        )
        encrypted_logit = plain_logit + error
        threshold = float(
            model.logit_thresholds[
                profile.threshold_policy
            ]
        )
        prediction = int(encrypted_logit >= threshold)
        return plain_logit, encrypted_logit, prediction

    def dispatch(
        flows: list[dict[str, Any]],
        profile: ExecutionProfile,
        dispatch_time: float,
        target_batch_size: int,
    ) -> None:
        nonlocal server_available

        measured = sampler.sample_performance(profile)
        service_seconds = measured["service_seconds"]

        start_time = max(float(dispatch_time), server_available)
        completion_time = start_time + service_seconds
        server_available = completion_time

        actual_count = len(flows)
        total_ciphertext_bytes = (
            measured["input_ciphertext_bytes"]
            + measured["output_ciphertext_bytes"]
        )
        bytes_per_actual_flow = (
            total_ciphertext_bytes / max(actual_count, 1)
        )

        completed_rows = []
        for flow in flows:
            plain_logit, encrypted_logit, prediction = predict_flow(
                flow,
                profile,
            )
            arrival_time = float(flow["arrival_time"])
            queue_delay = start_time - arrival_time
            latency = completion_time - arrival_time
            deadline = float(flow["deadline_seconds"])

            completed_rows.append(
                {
                    **flow,
                    "policy": policy,
                    "profile_id": profile.profile_id,
                    "model_id": profile.model_id,
                    "context_id": profile.context_id,
                    "threshold_policy": profile.threshold_policy,
                    "kernel": profile.kernel,
                    "target_batch_size": target_batch_size,
                    "actual_batch_size": actual_count,
                    "batch_fill_ratio": (
                        actual_count / max(target_batch_size, 1)
                    ),
                    "dispatch_time": dispatch_time,
                    "service_start_time": start_time,
                    "completion_time": completion_time,
                    "queue_delay_seconds": queue_delay,
                    "service_seconds": service_seconds,
                    "arrival_to_decision_seconds": latency,
                    "deadline_violation": bool(latency > deadline),
                    "ciphertext_bytes": bytes_per_actual_flow,
                    "plain_logit": plain_logit,
                    "encrypted_logit": encrypted_logit,
                    "prediction": prediction,
                    "decision_missing": False,
                    "server_backlog_at_assignment_seconds": max(
                        0.0,
                        server_available - float(dispatch_time),
                    ),
                }
            )

        event_push(
            event_heap,
            sequence,
            completion_time,
            "COMPLETE",
            completed_rows,
        )

    def batch_key(profile: ExecutionProfile) -> tuple:
        return (
            profile.model_id,
            profile.context_id,
            profile.threshold_policy,
            profile.kernel,
            profile.batch_size,
        )

    def flush_batch(
        key: tuple,
        now: float,
        expected_version: int | None = None,
    ) -> None:
        batch = pending_batches.get(key)
        if not batch or not batch["flows"]:
            return

        if (
            expected_version is not None
            and batch["version"] != expected_version
        ):
            return

        flows = batch["flows"]
        profile = batch["profile"]
        target_batch_size = int(profile.batch_size)

        pending_batches.pop(key, None)
        dispatch(
            flows=flows,
            profile=profile,
            dispatch_time=now,
            target_batch_size=target_batch_size,
        )

    while event_heap:
        (
            now,
            _priority,
            _sequence,
            event_type,
            payload,
        ) = heapq.heappop(event_heap)

        prune_deques(now)

        if event_type == "COMPLETE":
            for row in payload:
                results.append(row)
                recent_completions.append(row)
            continue

        if event_type == "TICK":
            if controller is None:
                continue

            attack_window_rows = [
                row
                for row in recent_completions
                if row["completion_time"]
                >= now - controller_config.threat_window_seconds
            ]
            latency_window_rows = [
                row
                for row in recent_completions
                if row["completion_time"]
                >= now - controller_config.latency_window_seconds
            ]

            observed_attack_rate = (
                float(
                    np.mean(
                        [
                            row["prediction"]
                            for row in attack_window_rows
                        ]
                    )
                )
                if attack_window_rows
                else 0.0
            )
            observed_arrival_rate = (
                len(recent_arrivals)
                / controller_config.arrival_window_seconds
            )
            recent_urgent_ratio = (
                float(
                    np.mean(
                        [
                            urgent
                            for _, urgent in recent_urgent_arrivals
                        ]
                    )
                )
                if recent_urgent_arrivals
                else 0.0
            )
            server_backlog = max(0.0, server_available - now)

            controller.update(
                now=now,
                observed_attack_rate=observed_attack_rate,
                observed_arrival_rate=observed_arrival_rate,
                communication_pressure=last_communication_pressure,
                recent_urgent_ratio=recent_urgent_ratio,
                server_backlog_seconds=server_backlog,
            )
            continue

        if event_type == "BATCH_TIMEOUT":
            key = tuple(payload["key"])
            flush_batch(
                key=key,
                now=now,
                expected_version=int(payload["version"]),
            )
            continue

        if event_type != "ARRIVAL":
            raise RuntimeError(f"Unknown event type: {event_type}")

        flow = dict(payload)
        recent_arrivals.append(now)
        recent_urgent_arrivals.append(
            (now, bool(flow["urgent"]))
        )
        last_communication_pressure = float(
            flow["communication_pressure"]
        )

        profile = profile_for_flow(
            policy=policy,
            flow=flow,
            controller=controller,
        )

        if profile is None:
            # A fixed L32 policy cannot evaluate a flow whose final eight
            # features are unavailable. No alert is equivalent to a negative
            # decision for detection accounting.
            row = {
                **flow,
                "policy": policy,
                "profile_id": "UNSCORABLE_MISSING_TELEMETRY",
                "model_id": "L32",
                "context_id": None,
                "threshold_policy": None,
                "kernel": None,
                "target_batch_size": 0,
                "actual_batch_size": 0,
                "batch_fill_ratio": 0.0,
                "dispatch_time": now,
                "service_start_time": now,
                "completion_time": now,
                "queue_delay_seconds": 0.0,
                "service_seconds": 0.0,
                "arrival_to_decision_seconds": 0.0,
                "deadline_violation": True,
                "ciphertext_bytes": 0.0,
                "plain_logit": None,
                "encrypted_logit": None,
                "prediction": 0,
                "decision_missing": True,
                "server_backlog_at_assignment_seconds": max(
                    0.0,
                    server_available - now,
                ),
            }
            event_push(
                event_heap,
                sequence,
                now,
                "COMPLETE",
                [row],
            )
            continue

        if profile.kernel == "direct_dot":
            dispatch(
                flows=[flow],
                profile=profile,
                dispatch_time=now,
                target_batch_size=1,
            )
            continue

        key = batch_key(profile)
        batch = pending_batches.get(key)

        if batch is None:
            batch = {
                "profile": profile,
                "flows": [],
                "version": 1,
            }
            pending_batches[key] = batch

            timeout_seconds = (
                controller_config.batch8_max_wait_seconds
                if profile.batch_size == 8
                else controller_config.batch32_max_wait_seconds
            )
            event_push(
                event_heap,
                sequence,
                now + timeout_seconds,
                "BATCH_TIMEOUT",
                {
                    "key": list(key),
                    "version": batch["version"],
                },
            )

        batch["flows"].append(flow)

        if len(batch["flows"]) >= profile.batch_size:
            flush_batch(
                key=key,
                now=now,
                expected_version=batch["version"],
            )

    # All timeout events are already in the event heap, so no batch should
    # remain. This guard handles an empty/degenerate trace safely.
    for key in list(pending_batches):
        flush_batch(key=key, now=server_available)

    result_frame = pd.DataFrame(results).sort_values(
        ["flow_id", "completion_time"]
    ).reset_index(drop=True)

    timeline = (
        pd.DataFrame(controller.timeline)
        if controller is not None
        else pd.DataFrame()
    )

    metadata = {
        "policy": policy,
        "controller_switches": (
            controller.state.switches
            if controller is not None
            else 0
        ),
        "simulation_end_time": float(
            result_frame["completion_time"].max()
        )
        if not result_frame.empty
        else 0.0,
        "trace_end_time": trace_end,
    }

    return result_frame, timeline, metadata


# =====================================================================
# RUN METRICS
# =====================================================================

def summarize_run(
    results: pd.DataFrame,
    timeline: pd.DataFrame,
    metadata: dict[str, Any],
    scenario_id: str,
    seed: int,
    policy: str,
) -> dict[str, Any]:
    y_true = results["true_label"].to_numpy(dtype=np.int8)
    predictions = results["prediction"].to_numpy(dtype=np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    probabilities = sigmoid(
        results["encrypted_logit"]
        .fillna(-50.0)
        .to_numpy(dtype=np.float64)
    )

    duration = max(
        float(metadata["simulation_end_time"]),
        1e-12,
    )
    trace_duration = max(
        float(metadata["trace_end_time"]),
        1e-12,
    )

    profile_counts = (
        results["profile_id"]
        .value_counts(normalize=True)
        .to_dict()
    )
    kernel_counts = (
        results["kernel"]
        .fillna("NONE")
        .value_counts(normalize=True)
        .to_dict()
    )

    processed = results[~results["decision_missing"]]
    packed = processed[
        processed["kernel"].eq("packed_matmul")
    ]

    return {
        "scenario_id": scenario_id,
        "seed": seed,
        "policy": policy,
        "flows": int(len(results)),
        "attacks": int((y_true == 1).sum()),
        "normals": int((y_true == 0).sum()),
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
        "mean_latency_seconds": float(
            results["arrival_to_decision_seconds"].mean()
        ),
        "p50_latency_seconds": float(
            results["arrival_to_decision_seconds"].quantile(0.50)
        ),
        "p95_latency_seconds": float(
            results["arrival_to_decision_seconds"].quantile(0.95)
        ),
        "p99_latency_seconds": float(
            results["arrival_to_decision_seconds"].quantile(0.99)
        ),
        "mean_queue_delay_seconds": float(
            results["queue_delay_seconds"].mean()
        ),
        "p95_queue_delay_seconds": float(
            results["queue_delay_seconds"].quantile(0.95)
        ),
        "deadline_violation_rate": float(
            results["deadline_violation"].mean()
        ),
        "decision_missing_rate": float(
            results["decision_missing"].mean()
        ),
        "total_ciphertext_bytes": float(
            results["ciphertext_bytes"].sum()
        ),
        "mean_ciphertext_bytes_per_flow": float(
            results["ciphertext_bytes"].mean()
        ),
        "processed_throughput_flows_per_second": float(
            len(results) / duration
        ),
        "arrival_rate_flows_per_second": float(
            len(results) / trace_duration
        ),
        "simulation_makespan_seconds": duration,
        "trace_duration_seconds": trace_duration,
        "controller_switches": int(
            metadata["controller_switches"]
        ),
        "controller_switches_per_minute": float(
            metadata["controller_switches"]
            / max(trace_duration / 60.0, 1e-12)
        ),
        "packed_flow_fraction": float(
            processed["kernel"].eq("packed_matmul").mean()
        )
        if len(processed)
        else 0.0,
        "mean_batch_fill_ratio": float(
            packed["batch_fill_ratio"].mean()
        )
        if len(packed)
        else 0.0,
        "profile_usage": profile_counts,
        "kernel_usage": kernel_counts,
        "controller_timeline_rows": int(len(timeline)),
    }


# =====================================================================
# STAGES 1–3: INPUT FREEZE, TRACE GENERATION, POLICY REPLAY
# =====================================================================

def run_input_freeze(
    config: Phase2CConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    output = config.output_root / "01_inputs"
    output.mkdir(parents=True, exist_ok=True)

    input_path = output / "controller_inputs.json"
    scenario_path = output / "scenario_definitions.json"

    source_paths = [
        config.phase1_root / "shared" / "processed_arrays.npz",
        config.phase1_root
        / "04_linear"
        / "linear_feature_sweep.csv",
        config.phase1_root
        / "04_linear"
        / "linear_models.joblib",
        config.phase1_root
        / "Phase2_CKKS"
        / "Phase2B_Targeted"
        / "phase2b_targeted_gate.json",
        config.phase1_root
        / "Phase2_CKKS"
        / "Phase2B_Targeted"
        / "03_fidelity"
        / "fidelity_all.csv",
        config.phase1_root
        / "Phase2_CKKS"
        / "Phase2B_Targeted"
        / "04_performance"
        / "performance_all.csv",
    ]

    signature = {
        **config.as_dict(),
        "source_hashes": {
            str(path.relative_to(config.phase1_root)): sha256_file(path)
            for path in source_paths
        },
    }

    required = [input_path, scenario_path]

    if checkpoints.valid(
        "input_freeze",
        signature,
        required,
    ):
        logger.info("Input freeze checkpoint valid; skipping.")
        return {
            "status": "skipped",
            "inputs": str(input_path),
        }

    data = load_experiment_data(config.phase1_root)

    input_payload = {
        "phase2b_gate": data.phase2b_gate,
        "final_profiles": data.final_profiles,
        "models": {
            "L24": {
                "source_model_key": data.L24.source_model_key,
                "feature_count": data.L24.feature_count,
                "probability_thresholds": (
                    data.L24.probability_thresholds
                ),
                "logit_thresholds": data.L24.logit_thresholds,
            },
            "L32": {
                "source_model_key": data.L32.source_model_key,
                "feature_count": data.L32.feature_count,
                "probability_thresholds": (
                    data.L32.probability_thresholds
                ),
                "logit_thresholds": data.L32.logit_thresholds,
            },
        },
        "policies": list(config.policies),
        "methodology_note": (
            "Arrival timestamps and operating scenarios are synthetic. "
            "Flow identities, labels, attack families, logits, CKKS error "
            "samples, latency samples, and ciphertext sizes are derived "
            "from the completed InSDN/Phase2B experiments."
        ),
    }

    atomic_json_dump(input_payload, input_path)
    atomic_json_dump(
        {
            scenario_id: SCENARIOS[scenario_id].as_dict()
            for scenario_id in config.scenario_ids
        },
        scenario_path,
    )

    checkpoints.mark(
        "input_freeze",
        signature,
        required,
    )

    return {
        "status": "completed",
        "inputs": str(input_path),
        "scenarios": str(scenario_path),
    }


def run_trace_generation(
    config: Phase2CConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    output = config.output_root / "02_traces"
    output.mkdir(parents=True, exist_ok=True)
    data = load_experiment_data(config.phase1_root)

    generated = []

    for scenario_id in config.scenario_ids:
        scenario = SCENARIOS[scenario_id]

        for seed in config.seeds:
            trace_path = (
                output
                / scenario_id
                / f"seed_{seed}.csv.gz"
            )
            trace_path.parent.mkdir(parents=True, exist_ok=True)

            checkpoint_name = (
                f"trace__{scenario_id}__seed{seed}"
            )
            signature = {
                **config.as_dict(),
                "scenario": scenario.as_dict(),
                "seed": seed,
                "processed_arrays_sha256": sha256_file(
                    config.phase1_root
                    / "shared"
                    / "processed_arrays.npz"
                ),
            }

            if checkpoints.valid(
                checkpoint_name,
                signature,
                [trace_path],
            ):
                logger.info(
                    "%s checkpoint valid; skipping.",
                    checkpoint_name,
                )
            else:
                logger.info(
                    "Generating trace %s seed %s",
                    scenario_id,
                    seed,
                )
                trace = generate_trace(
                    scenario=scenario,
                    seed=seed,
                    data=data,
                )
                trace.to_csv(
                    trace_path,
                    index=False,
                    compression="gzip",
                )
                checkpoints.mark(
                    checkpoint_name,
                    signature,
                    [trace_path],
                    metadata={"flows": len(trace)},
                )

            generated.append(trace_path)

    return {
        "status": "completed",
        "traces": len(generated),
    }


def run_policy_replays(
    config: Phase2CConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    trace_root = config.output_root / "02_traces"
    run_root = config.output_root / "03_runs"
    run_root.mkdir(parents=True, exist_ok=True)

    data = load_experiment_data(config.phase1_root)
    summaries = []

    total_runs = (
        len(config.scenario_ids)
        * len(config.seeds)
        * len(config.policies)
    )
    run_number = 0

    for scenario_id in config.scenario_ids:
        for seed in config.seeds:
            trace_path = (
                trace_root
                / scenario_id
                / f"seed_{seed}.csv.gz"
            )
            trace = pd.read_csv(trace_path)

            for policy in config.policies:
                run_number += 1
                output_dir = (
                    run_root
                    / scenario_id
                    / policy
                    / f"seed_{seed}"
                )
                output_dir.mkdir(parents=True, exist_ok=True)

                summary_path = output_dir / "summary.json"
                timeline_path = output_dir / "controller_timeline.csv.gz"
                detail_path = output_dir / "flow_results.csv.gz"

                save_details = (
                    config.save_all_details
                    or (
                        seed == config.seeds[0]
                        and policy in REPRESENTATIVE_DETAIL_POLICIES
                    )
                )
                required = [summary_path]
                if policy in ADAPTIVE_POLICIES:
                    required.append(timeline_path)
                if save_details:
                    required.append(detail_path)

                checkpoint_name = (
                    f"replay__{scenario_id}__{policy}__seed{seed}"
                )
                signature = {
                    **config.as_dict(),
                    "scenario_id": scenario_id,
                    "policy": policy,
                    "seed": seed,
                    "trace_sha256": sha256_file(trace_path),
                    "performance_sha256": sha256_file(
                        config.phase1_root
                        / "Phase2_CKKS"
                        / "Phase2B_Targeted"
                        / "04_performance"
                        / "performance_all.csv"
                    ),
                    "fidelity_sha256": sha256_file(
                        config.phase1_root
                        / "Phase2_CKKS"
                        / "Phase2B_Targeted"
                        / "03_fidelity"
                        / "fidelity_all.csv"
                    ),
                }

                if checkpoints.valid(
                    checkpoint_name,
                    signature,
                    required,
                ):
                    logger.info(
                        "%s checkpoint valid; skipping.",
                        checkpoint_name,
                    )
                else:
                    logger.info(
                        "Replaying %s (%d/%d)",
                        checkpoint_name,
                        run_number,
                        total_runs,
                    )

                    results, timeline, metadata = replay_policy(
                        trace=trace,
                        policy=policy,
                        seed=seed,
                        data=data,
                        controller_config=config.controller,
                    )
                    summary = summarize_run(
                        results=results,
                        timeline=timeline,
                        metadata=metadata,
                        scenario_id=scenario_id,
                        seed=seed,
                        policy=policy,
                    )
                    atomic_json_dump(summary, summary_path)

                    if policy in ADAPTIVE_POLICIES:
                        timeline.to_csv(
                            timeline_path,
                            index=False,
                            compression="gzip",
                        )

                    if save_details:
                        results.to_csv(
                            detail_path,
                            index=False,
                            compression="gzip",
                        )

                    checkpoints.mark(
                        checkpoint_name,
                        signature,
                        required,
                        metadata={
                            "flows": len(results),
                            "switches": metadata[
                                "controller_switches"
                            ],
                        },
                    )

                summaries.append(
                    json.loads(
                        summary_path.read_text(encoding="utf-8")
                    )
                )

    combined = pd.json_normalize(summaries)
    combined_path = run_root / "run_metrics.csv"
    combined.to_csv(combined_path, index=False)

    return {
        "status": "completed",
        "runs": len(summaries),
        "metrics": str(combined_path),
    }


# =====================================================================
# STATISTICS, FIGURES, FINAL CONTROLLER, AND GATE
# =====================================================================

SUMMARY_METRICS = (
    "macro_f1",
    "fpr",
    "fnr",
    "recall_attack",
    "p95_latency_seconds",
    "deadline_violation_rate",
    "mean_ciphertext_bytes_per_flow",
    "controller_switches_per_minute",
    "decision_missing_rate",
    "packed_flow_fraction",
)


def mean_ci95(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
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


def paired_wilcoxon(
    frame: pd.DataFrame,
    scenario_id: str,
    policy_a: str,
    policy_b: str,
    metric: str,
) -> dict[str, Any]:
    subset = frame[frame["scenario_id"].eq(scenario_id)]
    pivot = subset.pivot_table(
        index="seed",
        columns="policy",
        values=metric,
        aggfunc="first",
    )

    if policy_a not in pivot or policy_b not in pivot:
        return {"available": False}

    paired = pivot[[policy_a, policy_b]].dropna()
    if len(paired) < 2:
        return {"available": False}

    a = paired[policy_a].to_numpy(dtype=np.float64)
    b = paired[policy_b].to_numpy(dtype=np.float64)
    difference = a - b

    if np.allclose(difference, 0.0):
        statistic = 0.0
        p_value = 1.0
    else:
        statistic, p_value = stats.wilcoxon(
            a,
            b,
            zero_method="wilcox",
            alternative="two-sided",
        )

    return {
        "available": True,
        "scenario_id": scenario_id,
        "policy_a": policy_a,
        "policy_b": policy_b,
        "metric": metric,
        "n": int(len(paired)),
        "mean_difference_a_minus_b": float(
            np.mean(difference)
        ),
        "median_difference_a_minus_b": float(
            np.median(difference)
        ),
        "wilcoxon_statistic": float(statistic),
        "p_value": float(p_value),
    }


def choose_recommended_policy(
    summary: pd.DataFrame,
) -> dict[str, Any]:
    candidates = summary[
        summary["policy"].isin(
            {
                "ADAPTIVE_FULL_DUAL_CONTEXT",
                "ADAPTIVE_SINGLE_CONTEXT",
            }
        )
    ].copy()

    aggregate = (
        candidates.groupby("policy", as_index=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            fnr=("fnr", "mean"),
            deadline_violation_rate=(
                "deadline_violation_rate",
                "mean",
            ),
            mean_ciphertext_bytes_per_flow=(
                "mean_ciphertext_bytes_per_flow",
                "mean",
            ),
            p95_latency_seconds=(
                "p95_latency_seconds",
                "mean",
            ),
            controller_switches_per_minute=(
                "controller_switches_per_minute",
                "mean",
            ),
            decision_missing_rate=(
                "decision_missing_rate",
                "mean",
            ),
        )
    )

    if aggregate.empty:
        return {
            "recommended_policy": None,
            "reason": "No adaptive candidates were available.",
        }

    best_macro = float(aggregate["macro_f1"].max())
    eligible = aggregate[
        aggregate["macro_f1"] >= best_macro - 0.002
    ].copy()

    eligible = eligible.sort_values(
        [
            "decision_missing_rate",
            "deadline_violation_rate",
            "p95_latency_seconds",
            "mean_ciphertext_bytes_per_flow",
            "controller_switches_per_minute",
        ],
        ascending=True,
    )

    selected = eligible.iloc[0].to_dict()

    return {
        "recommended_policy": selected["policy"],
        "selection_rule": (
            "Retain policies within 0.002 macro-F1 of the best adaptive "
            "policy, then minimize missing decisions, deadline violations, "
            "p95 latency, communication, and switch rate in that order."
        ),
        "selected_metrics": selected,
        "all_adaptive_candidates": aggregate.to_dict(
            orient="records"
        ),
    }


def create_figures(
    config: Phase2CConfig,
    run_metrics: pd.DataFrame,
) -> None:
    figures = config.output_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    policy_order = list(config.policies)

    for metric, ylabel, filename in (
        ("macro_f1", "Macro-F1", "macro_f1_by_policy.png"),
        (
            "deadline_violation_rate",
            "Deadline violation rate",
            "deadline_violations_by_policy.png",
        ),
        (
            "p95_latency_seconds",
            "P95 arrival-to-decision latency (s)",
            "p95_latency_by_policy.png",
        ),
        (
            "mean_ciphertext_bytes_per_flow",
            "Mean ciphertext bytes per flow",
            "communication_by_policy.png",
        ),
        (
            "controller_switches_per_minute",
            "Controller switches per minute",
            "switch_rate_by_policy.png",
        ),
    ):
        plot = (
            run_metrics.groupby("policy")[metric]
            .mean()
            .reindex(policy_order)
            .dropna()
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(plot.index.astype(str), plot.values)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " across replay scenarios")
        ax.tick_params(axis="x", rotation=65)
        fig.tight_layout()
        fig.savefig(
            figures / filename,
            dpi=config.figure_dpi,
            bbox_inches="tight",
        )
        plt.close(fig)

    mixed = run_metrics[
        run_metrics["scenario_id"].eq("mixed")
    ]
    if not mixed.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        for policy, group in mixed.groupby("policy"):
            if policy not in ADAPTIVE_POLICIES:
                continue
            ax.scatter(
                group["mean_ciphertext_bytes_per_flow"],
                group["deadline_violation_rate"],
                label=policy,
            )
        ax.set_xlabel("Mean ciphertext bytes per flow")
        ax.set_ylabel("Deadline violation rate")
        ax.set_title(
            "Adaptive policy communication–deadline trade-off"
        )
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(
            figures / "adaptive_tradeoff_mixed.png",
            dpi=config.figure_dpi,
            bbox_inches="tight",
        )
        plt.close(fig)


def create_evaluation_bundle(
    config: Phase2CConfig,
) -> Path:
    bundle = (
        config.phase1_root.parent
        / "Adaptive_CKKS_InSDN_Phase2C_Evaluation.zip"
    )

    relative_files = [
        "phase2c_gate.json",
        "01_inputs/controller_inputs.json",
        "01_inputs/scenario_definitions.json",
        "03_runs/run_metrics.csv",
        "04_statistics/scenario_policy_summary.csv",
        "04_statistics/paired_tests.json",
        "04_statistics/adaptive_policy_recommendation.json",
        "05_ablations/ablation_summary.csv",
        "final_controller/final_controller_policy.json",
        "manifests/environment.json",
        "manifests/run_summary.json",
        "manifests/generated_files_manifest.json",
        "logs/phase2c.log",
    ]

    with zipfile.ZipFile(
        bundle,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for relative in relative_files:
            path = config.output_root / relative
            if path.exists():
                archive.write(
                    path,
                    arcname="Phase2C_Adaptive/" + relative,
                )

    return bundle


def run_report(
    config: Phase2CConfig,
    checkpoints: CheckpointManager,
    logger: Logger,
) -> dict[str, Any]:
    run_metrics = pd.read_csv(
        config.output_root / "03_runs" / "run_metrics.csv"
    )

    statistics_dir = config.output_root / "04_statistics"
    ablation_dir = config.output_root / "05_ablations"
    final_dir = config.output_root / "final_controller"
    manifests = config.output_root / "manifests"

    for directory in (
        statistics_dir,
        ablation_dir,
        final_dir,
        manifests,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for (
        scenario_id,
        policy,
    ), group in run_metrics.groupby(
        ["scenario_id", "policy"]
    ):
        row = {
            "scenario_id": scenario_id,
            "policy": policy,
        }
        for metric in SUMMARY_METRICS:
            statistics = mean_ci95(group[metric])
            for name, value in statistics.items():
                row[f"{metric}_{name}"] = value
        summary_rows.append(row)

    scenario_summary = pd.DataFrame(summary_rows)
    scenario_summary.to_csv(
        statistics_dir / "scenario_policy_summary.csv",
        index=False,
    )

    comparisons = {}
    baselines = (
        "STATIC_L32_STRICT_DIRECT",
        "STATIC_L32_HIGH_S40_DIRECT",
        "STATIC_L24_BALANCED_DIRECT",
        "STATIC_L32_STRICT_BATCH8",
        "STATIC_L32_STRICT_BATCH32",
    )
    test_metrics = (
        "macro_f1",
        "fnr",
        "p95_latency_seconds",
        "deadline_violation_rate",
        "mean_ciphertext_bytes_per_flow",
    )

    for scenario_id in config.scenario_ids:
        for baseline in baselines:
            for metric in test_metrics:
                key = (
                    f"{scenario_id}__ADAPTIVE_FULL_DUAL_CONTEXT"
                    f"__vs__{baseline}__{metric}"
                )
                comparisons[key] = paired_wilcoxon(
                    run_metrics,
                    scenario_id,
                    "ADAPTIVE_FULL_DUAL_CONTEXT",
                    baseline,
                    metric,
                )

    atomic_json_dump(
        comparisons,
        statistics_dir / "paired_tests.json",
    )

    recommendation = choose_recommended_policy(run_metrics)
    atomic_json_dump(
        recommendation,
        statistics_dir
        / "adaptive_policy_recommendation.json",
    )

    ablation_policies = (
        "ADAPTIVE_FULL_DUAL_CONTEXT",
        "ADAPTIVE_SINGLE_CONTEXT",
        "ADAPTIVE_NO_HYSTERESIS",
        "ADAPTIVE_NO_PACKING",
        "ADAPTIVE_FIXED_THRESHOLD",
    )
    ablation_summary = (
        run_metrics[
            run_metrics["policy"].isin(ablation_policies)
        ]
        .groupby("policy", as_index=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            fpr=("fpr", "mean"),
            fnr=("fnr", "mean"),
            p95_latency_seconds=(
                "p95_latency_seconds",
                "mean",
            ),
            deadline_violation_rate=(
                "deadline_violation_rate",
                "mean",
            ),
            mean_ciphertext_bytes_per_flow=(
                "mean_ciphertext_bytes_per_flow",
                "mean",
            ),
            controller_switches_per_minute=(
                "controller_switches_per_minute",
                "mean",
            ),
            decision_missing_rate=(
                "decision_missing_rate",
                "mean",
            ),
            packed_flow_fraction=(
                "packed_flow_fraction",
                "mean",
            ),
        )
    )
    ablation_summary.to_csv(
        ablation_dir / "ablation_summary.csv",
        index=False,
    )

    recommended_policy = recommendation.get(
        "recommended_policy"
    )

    final_policy = {
        "recommended_replay_policy": recommended_policy,
        "operational_states": {
            "NORMAL": {
                "model_id": "L32",
                "context_id": "lin8192_s40_compact",
                "threshold_policy": "target_fpr_1pct",
                "kernel": "direct_dot",
            },
            "ELEVATED_THREAT_DUAL_CONTEXT": {
                "model_id": "L32",
                "context_id": "lin8192_s35_compact",
                "threshold_policy": "target_fpr_2pct",
                "kernel": "direct_dot",
            },
            "ELEVATED_THREAT_SINGLE_CONTEXT": {
                "model_id": "L32",
                "context_id": "lin8192_s40_compact",
                "threshold_policy": "target_fpr_2pct",
                "kernel": "direct_dot",
            },
            "TELEMETRY_FALLBACK": {
                "model_id": "L24",
                "context_id": "lin8192_s35_compact",
                "threshold_policy": "target_fpr_2pct",
                "kernel": "direct_dot",
            },
            "COMMUNICATION_PRESSURE_MODERATE": {
                "kernel": "packed_matmul",
                "batch_size": 8,
                "restriction": (
                    "Only non-urgent, strict-mode flows with relaxed "
                    "deadlines and measured arrival rate within packed "
                    "service capacity."
                ),
            },
            "COMMUNICATION_PRESSURE_SEVERE": {
                "kernel": "packed_matmul",
                "batch_size": 32,
                "restriction": (
                    "Only delay-tolerant, low-arrival-rate intervals. "
                    "Flush on timeout or deadline guard."
                ),
            },
        },
        "controller_parameters": config.controller.as_dict(),
        "scope_note": (
            "These policies were evaluated through measured workload replay. "
            "Phase 3 must validate them in the Mininet/Ryu/Open vSwitch path."
        ),
    }
    atomic_json_dump(
        final_policy,
        final_dir / "final_controller_policy.json",
    )

    create_figures(config, run_metrics)

    expected_runs = (
        len(config.scenario_ids)
        * len(config.seeds)
        * len(config.policies)
    )
    adaptive_rows = run_metrics[
        run_metrics["policy"].isin(
            {
                "ADAPTIVE_FULL_DUAL_CONTEXT",
                "ADAPTIVE_SINGLE_CONTEXT",
            }
        )
    ]

    adaptive_complete = (
        len(run_metrics) == expected_runs
        and not adaptive_rows.empty
        and np.isfinite(
            adaptive_rows[
                [
                    "macro_f1",
                    "p95_latency_seconds",
                    "deadline_violation_rate",
                    "mean_ciphertext_bytes_per_flow",
                ]
            ].to_numpy(dtype=np.float64)
        ).all()
        and float(
            adaptive_rows["decision_missing_rate"].max()
        )
        == 0.0
    )

    status = (
        "READY_FOR_PHASE3_SDN"
        if adaptive_complete
        else "CHECK_REQUIRED"
    )

    gate = {
        "status": status,
        "preset": config.preset,
        "expected_runs": expected_runs,
        "completed_runs": int(len(run_metrics)),
        "adaptive_runs_complete": adaptive_complete,
        "recommended_policy": recommended_policy,
        "methodology_scope": (
            "Synthetic arrival scenarios replay actual InSDN test flows "
            "using measured Phase2B CKKS error, latency, and communication "
            "distributions."
        ),
        "next_phase": [
            "Integrate the selected controller with Ryu and Open vSwitch.",
            "Collect flow statistics in Mininet.",
            "Encrypt selected features at the data-owner boundary.",
            "Run the selected CKKS profile at the inference service.",
            "Decrypt only the output logit at the key owner.",
            "Install rate-limit, drop, or quarantine OpenFlow actions.",
            "Measure complete packet/flow observation-to-mitigation latency.",
        ],
    }

    atomic_json_dump(
        gate,
        config.output_root / "phase2c_gate.json",
    )

    manifest_path = (
        manifests / "generated_files_manifest.json"
    )
    build_file_manifest(
        config.output_root,
        manifest_path,
    )

    bundle = create_evaluation_bundle(config)
    gate["evaluation_bundle"] = str(bundle)
    atomic_json_dump(
        gate,
        config.output_root / "phase2c_gate.json",
    )

    logger.info("Phase 2C finished: %s", status)
    logger.info("Evaluation bundle: %s", bundle)

    return gate


# =====================================================================
# MAIN RUNNER
# =====================================================================

STAGES = (
    "input_freeze",
    "traces",
    "replays",
    "report",
)


def create_output_directories(output_root: Path) -> None:
    for relative in (
        "checkpoints",
        "logs",
        "manifests",
        "01_inputs",
        "02_traces",
        "03_runs",
        "04_statistics",
        "05_ablations",
        "figures",
        "final_controller",
    ):
        (output_root / relative).mkdir(
            parents=True,
            exist_ok=True,
        )


def validate_inputs(phase1_root: Path) -> None:
    targeted = (
        phase1_root
        / "Phase2_CKKS"
        / "Phase2B_Targeted"
    )
    required = [
        phase1_root / "shared" / "processed_arrays.npz",
        phase1_root
        / "04_linear"
        / "linear_feature_sweep.csv",
        phase1_root
        / "04_linear"
        / "linear_models.joblib",
        targeted / "phase2b_targeted_gate.json",
        targeted / "03_fidelity" / "fidelity_all.csv",
        targeted / "04_performance" / "performance_all.csv",
        targeted
        / "final_profiles"
        / "final_linear_profiles.json",
    ]

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required Phase 1/2B artifacts:\n"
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
            "[runner] Drive mount skipped or unavailable: "
            f"{exc}"
        )


def preset_config(
    preset: str,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    if preset == "quick":
        return (
            (42, 52, 62),
            (
                "threat_burst",
                "communication_pressure",
                "telemetry_loss",
                "mixed",
            ),
        )

    return (
        (42, 52, 62, 72, 82),
        tuple(SCENARIOS.keys()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2C adaptive CKKS controller workload replay."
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
        choices=STAGES,
        default=None,
    )
    parser.add_argument("--force-section", default=None)
    parser.add_argument("--force-all", action="store_true")
    parser.add_argument(
        "--save-all-details",
        action="store_true",
    )

    args = parser.parse_args()

    repair_working_directory()

    if not args.no_mount_drive:
        maybe_mount_drive()
        repair_working_directory()

    phase1_root = Path(
        args.phase1_root
    ).expanduser().resolve()

    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else (
            phase1_root
            / "Phase2_CKKS"
            / "Phase2C_Adaptive"
        )
    )

    validate_inputs(phase1_root)
    create_output_directories(output_root)

    seeds, scenario_ids = preset_config(args.preset)

    config = Phase2CConfig(
        phase1_root=phase1_root,
        output_root=output_root,
        preset=args.preset,
        seeds=seeds,
        scenario_ids=scenario_ids,
        policies=POLICIES,
        save_all_details=args.save_all_details,
    )

    checkpoints = CheckpointManager(
        output_root / "checkpoints"
    )
    logger = Logger(
        output_root / "logs" / "phase2c.log"
    )

    if args.force_all:
        checkpoints.invalidate_all()
    elif args.force_section:
        checkpoints.invalidate_prefix(args.force_section)

    environment = {
        "python": sys.version,
        "platform": sys.platform,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "cpu_count": os.cpu_count(),
        "config": config.as_dict(),
        "methodology_note": (
            "This phase uses measured workload replay, not live SDN "
            "traffic. Synthetic scenario timestamps are explicitly "
            "separated from source-derived InSDN and Phase2B evidence."
        ),
    }
    atomic_json_dump(
        environment,
        output_root / "manifests" / "environment.json",
    )

    started = time.time()
    completed: dict[str, Any] = {}

    try:
        logger.info("Phase 2C adaptive replay started.")

        completed["input_freeze"] = run_input_freeze(
            config,
            checkpoints,
            logger,
        )
        if args.stop_after == "input_freeze":
            print(json.dumps(completed, indent=2, default=str))
            return

        completed["traces"] = run_trace_generation(
            config,
            checkpoints,
            logger,
        )
        if args.stop_after == "traces":
            print(json.dumps(completed, indent=2, default=str))
            return

        completed["replays"] = run_policy_replays(
            config,
            checkpoints,
            logger,
        )
        if args.stop_after == "replays":
            print(json.dumps(completed, indent=2, default=str))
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
            "gate": str(output_root / "phase2c_gate.json"),
        }
        atomic_json_dump(
            run_summary,
            output_root / "manifests" / "run_summary.json",
        )

        # Refresh the generated-file manifest and evaluation bundle after
        # run_summary is written so the handoff evidence is complete.
        build_file_manifest(
            output_root,
            output_root
            / "manifests"
            / "generated_files_manifest.json",
        )
        bundle = create_evaluation_bundle(config)
        logger.info("Final evaluation bundle refreshed: %s", bundle)

        print(json.dumps(run_summary, indent=2, default=str))

    except Exception:
        logger.error(
            "Phase 2C failed:\n%s",
            traceback.format_exc(),
        )
        raise


if __name__ == "__main__":
    main()
