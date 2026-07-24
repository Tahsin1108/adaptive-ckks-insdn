from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import PipelineConfig
from ..paths import PipelinePaths
from ..utils.checkpoint import CheckpointManager
from ..utils.io_utils import atomic_json_dump, sha256_file
from ..utils.metrics import (
    binary_metrics,
    threshold_for_target_fpr,
    threshold_max_macro_f1,
)
from ..utils.repro import seed_everything


SECTION = "section_05_neural"


class ShallowMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        activation: str,
    ):
        super().__init__()
        if activation not in {"square", "relu"}:
            raise ValueError("Unsupported activation.")
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.activation = activation

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(inputs)
        hidden = (
            hidden * hidden
            if self.activation == "square"
            else torch.relu(hidden)
        )
        return self.fc2(hidden).squeeze(-1)


def probabilities(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(
                X[start:start + batch_size]
            ).to(device)
            logits = model(batch)
            output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int,
    activation: str,
    learning_rate: float,
    seed: int,
    config: PipelineConfig,
    device: torch.device,
) -> tuple[ShallowMLP, dict[str, Any]]:
    seed_everything(seed)
    model = ShallowMLP(
        X_train.shape[1],
        hidden_dim,
        activation,
    ).to(device)

    negatives = float((y_train == 0).sum())
    positives = float((y_train == 1).sum())
    pos_weight = torch.tensor(
        [negatives / max(positives, 1.0)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=config.weight_decay,
    )

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )

    best_state = None
    best_macro_f1 = -np.inf
    best_epoch = -1
    stale = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite neural loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )
            optimizer.step()
            total_loss += float(loss.item()) * len(features)
            seen += len(features)

        val_probabilities = probabilities(
            model,
            X_val,
            device,
            config.inference_batch_size,
        )
        threshold = threshold_max_macro_f1(
            y_val,
            val_probabilities,
        )
        val_metrics = binary_metrics(
            y_val,
            val_probabilities,
            threshold,
        )
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            **{
                f"val_{name}": value
                for name, value in val_metrics.items()
            },
        })

        if val_metrics["macro_f1"] > best_macro_f1 + 1e-6:
            best_macro_f1 = val_metrics["macro_f1"]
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

    if best_state is None:
        raise RuntimeError("No valid neural checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)

    val_probabilities = probabilities(
        model,
        X_val,
        device,
        config.inference_batch_size,
    )
    threshold = threshold_max_macro_f1(
        y_val,
        val_probabilities,
    )
    target_fpr_threshold = threshold_for_target_fpr(
        y_val,
        val_probabilities,
        config.target_fpr,
    )
    return model, {
        "activation": activation,
        "hidden_dim": hidden_dim,
        "learning_rate": learning_rate,
        "seed": seed,
        "best_epoch": best_epoch,
        "train_seconds": time.perf_counter() - started,
        "threshold_macro_f1": threshold,
        "threshold_target_fpr": target_fpr_threshold,
        "validation_metrics": binary_metrics(
            y_val,
            val_probabilities,
            threshold,
        ),
        "history": history,
    }


def run(
    config: PipelineConfig,
    paths: PipelinePaths,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    arrays_path = paths.shared / "processed_arrays.npz"
    sweep_path = paths.neural / "neural_sweep.csv"
    best_square_path = paths.neural / "best_square.json"
    best_relu_path = paths.neural / "best_relu.json"

    payload = {
        **config.as_serializable_dict(),
        "processed_arrays_sha256": sha256_file(arrays_path),
    }
    required = [sweep_path, best_square_path, best_relu_path]
    checkpoint_valid = checkpoints.is_valid(SECTION, payload, required)
    if checkpoint_valid:
        try:
            square_meta = json.loads(
                best_square_path.read_text(encoding="utf-8")
            )
            relu_meta = json.loads(
                best_relu_path.read_text(encoding="utf-8")
            )
            dynamic_required = [
                paths.neural / f"{square_meta['model_key']}.pt",
                paths.neural / f"{square_meta['model_key']}_predictions.npz",
                paths.neural / f"{relu_meta['model_key']}.pt",
                paths.neural / f"{relu_meta['model_key']}_predictions.npz",
            ]
            checkpoint_valid = all(path.exists() for path in dynamic_required)
        except Exception:
            checkpoint_valid = False
    if checkpoint_valid:
        logger.info("%s checkpoint valid; skipping.", SECTION)
        return {"status": "skipped", "sweep": str(sweep_path)}

    arrays = np.load(arrays_path, allow_pickle=True)
    X_train = arrays["X_train"]
    X_val = arrays["X_val"]
    X_test = arrays["X_test"]
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]

    feature_count = min(
        config.default_feature_count,
        X_train.shape[1],
    )
    X_train = X_train[:, :feature_count]
    X_val = X_val[:, :feature_count]
    X_test = X_test[:, :feature_count]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    logger.info("Neural training device: %s", device)

    rows = []
    for activation in ("square", "relu"):
        for hidden_dim in config.hidden_widths:
            for learning_rate in config.learning_rates:
                for seed in config.seeds:
                    key = (
                        f"{activation}_k{feature_count}_h{hidden_dim}"
                        f"_lr{learning_rate}_seed{seed}"
                    )
                    model_path = paths.neural / f"{key}.pt"
                    metadata_path = paths.neural / f"{key}.json"
                    history_path = paths.neural / f"{key}_history.csv"

                    if model_path.exists() and metadata_path.exists():
                        metadata = json.loads(
                            metadata_path.read_text(encoding="utf-8")
                        )
                        model = ShallowMLP(
                            feature_count,
                            hidden_dim,
                            activation,
                        ).to(device)
                        model.load_state_dict(
                            torch.load(
                                model_path,
                                map_location=device,
                            )
                        )
                    else:
                        model, metadata = train_model(
                            X_train,
                            y_train,
                            X_val,
                            y_val,
                            hidden_dim,
                            activation,
                            learning_rate,
                            seed,
                            config,
                            device,
                        )
                        history = metadata.pop("history")
                        torch.save(model.state_dict(), model_path)
                        pd.DataFrame(history).to_csv(
                            history_path,
                            index=False,
                        )
                        atomic_json_dump(metadata, metadata_path)

                    threshold = float(
                        metadata["threshold_macro_f1"]
                    )
                    val_probabilities = probabilities(
                        model,
                        X_val,
                        device,
                        config.inference_batch_size,
                    )
                    test_probabilities = probabilities(
                        model,
                        X_test,
                        device,
                        config.inference_batch_size,
                    )
                    val_metrics = binary_metrics(
                        y_val,
                        val_probabilities,
                        threshold,
                    )
                    test_metrics = binary_metrics(
                        y_test,
                        test_probabilities,
                        threshold,
                    )
                    np.savez_compressed(
                        paths.neural / f"{key}_predictions.npz",
                        val_probabilities=val_probabilities,
                        test_probabilities=test_probabilities,
                    )
                    rows.append({
                        "model_key": key,
                        "activation": activation,
                        "feature_count": feature_count,
                        "hidden_dim": hidden_dim,
                        "learning_rate": learning_rate,
                        "seed": seed,
                        "best_epoch": metadata["best_epoch"],
                        "train_seconds": metadata["train_seconds"],
                        **{
                            f"val_{name}": value
                            for name, value in val_metrics.items()
                        },
                        **{
                            f"test_{name}": value
                            for name, value in test_metrics.items()
                        },
                    })

    sweep = pd.DataFrame(rows).sort_values(
        ["val_macro_f1", "val_fpr"],
        ascending=[False, True],
    ).reset_index(drop=True)
    sweep.to_csv(sweep_path, index=False)

    square = (
        sweep[sweep["activation"].eq("square")]
        .sort_values(
            ["val_macro_f1", "val_fpr"],
            ascending=[False, True],
        )
        .iloc[0]
        .to_dict()
    )
    relu = (
        sweep[sweep["activation"].eq("relu")]
        .sort_values(
            ["val_macro_f1", "val_fpr"],
            ascending=[False, True],
        )
        .iloc[0]
        .to_dict()
    )
    atomic_json_dump(square, best_square_path)
    atomic_json_dump(relu, best_relu_path)

    checkpoints.mark_done(
        SECTION,
        payload,
        required,
        metadata={
            "device": str(device),
            "best_square": square,
            "best_relu": relu,
        },
    )
    return {
        "status": "completed",
        "best_square": square["model_key"],
        "best_relu": relu["model_key"],
    }
