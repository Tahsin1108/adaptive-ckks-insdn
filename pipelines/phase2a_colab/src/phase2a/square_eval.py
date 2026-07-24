from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import Phase2AConfig
from .data_pipeline import PreparedData
from .metrics import binary_metrics, threshold_max_macro_f1


class SquareMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        hidden = self.fc1(x)
        return self.fc2(hidden * hidden).squeeze(-1)


def _probabilities(model, X, device, batch_size):
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(
                X[start:start + batch_size]
            ).to(device)
            output.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(output)


def _train(
    prepared: PreparedData,
    config: Phase2AConfig,
    seed: int,
    device,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    count = min(
        config.square_feature_count,
        prepared.X_train.shape[1],
    )
    model = SquareMLP(
        count, config.square_hidden_width
    ).to(device)

    negatives = float((prepared.y_train == 0).sum())
    positives = float((prepared.y_train == 1).sum())
    pos_weight = torch.tensor(
        [negatives / max(positives, 1.0)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.square_learning_rate,
        weight_decay=1e-4,
    )
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(prepared.X_train[:, :count]),
            torch.from_numpy(
                prepared.y_train.astype(np.float32)
            ),
        ),
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=0,
    )

    best_state = None
    best_score = -np.inf
    stale = 0
    best_epoch = -1
    started = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite square-MLP loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=5.0
            )
            optimizer.step()

        val_probabilities = _probabilities(
            model,
            prepared.X_val[:, :count],
            device,
            config.inference_batch_size,
        )
        threshold = threshold_max_macro_f1(
            prepared.y_val, val_probabilities
        )
        score = binary_metrics(
            prepared.y_val, val_probabilities, threshold
        )["macro_f1"]

        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break

    model.load_state_dict(best_state)
    model.to(device)
    return model, count, best_epoch, time.perf_counter() - started


def evaluate_square_ablation(
    prepared: PreparedData,
    config: Phase2AConfig,
    context: dict[str, Any],
) -> pd.DataFrame:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    rows = []
    for seed in config.square_seeds:
        model, count, best_epoch, train_seconds = _train(
            prepared, config, seed, device
        )
        val_probabilities = _probabilities(
            model,
            prepared.X_val[:, :count],
            device,
            config.inference_batch_size,
        )
        threshold = threshold_max_macro_f1(
            prepared.y_val, val_probabilities
        )
        test_probabilities = _probabilities(
            model,
            prepared.X_test[:, :count],
            device,
            config.inference_batch_size,
        )
        rows.append(
            {
                **context,
                "seed": seed,
                "feature_count": count,
                "hidden_width": config.square_hidden_width,
                "best_epoch": best_epoch,
                "train_seconds": train_seconds,
                **{
                    f"val_{name}": value
                    for name, value in binary_metrics(
                        prepared.y_val,
                        val_probabilities,
                        threshold,
                    ).items()
                },
                **{
                    f"test_{name}": value
                    for name, value in binary_metrics(
                        prepared.y_test,
                        test_probabilities,
                        threshold,
                    ).items()
                },
            }
        )
    return pd.DataFrame(rows)
