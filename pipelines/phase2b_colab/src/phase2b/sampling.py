from __future__ import annotations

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
