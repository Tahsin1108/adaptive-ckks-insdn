from __future__ import annotations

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
