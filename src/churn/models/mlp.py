"""Multi-Layer Perceptron (PyTorch) para previsão de churn."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from churn.config import MLPConfig
from churn.logging_conf import get_logger

logger = get_logger(__name__)


class ChurnMLP(nn.Module):
    """MLP com BatchNorm + ReLU + Dropout. Saída logit (1 unidade)."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class TrainHistory:
    train_loss: list[float]
    val_loss: list[float]
    val_auc: list[float]
    best_epoch: int
    best_val_loss: float


def _make_loader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, drop_last: bool = False
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X)).float(),
        torch.from_numpy(y).float(),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: MLPConfig,
    checkpoint_path: Path | None = None,
    device: str = "cpu",
) -> tuple[ChurnMLP, TrainHistory]:
    """Treina MLP com early stopping baseado em val_loss."""
    from sklearn.metrics import roc_auc_score

    input_dim = X_train.shape[1]
    pos_weight_value = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    pos_weight = torch.tensor([pos_weight_value], device=device)

    model = ChurnMLP(input_dim, cfg.hidden_dims, cfg.dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    train_loader = _make_loader(X_train, y_train, cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = _make_loader(X_val, y_val, cfg.batch_size, shuffle=False)

    history = TrainHistory([], [], [], 0, float("inf"))
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
        train_loss = running / len(train_loader.dataset)

        model.eval()
        v_loss_total = 0.0
        all_proba, all_y = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                v_loss_total += criterion(logits, yb).item() * xb.size(0)
                all_proba.append(torch.sigmoid(logits).cpu().numpy())
                all_y.append(yb.cpu().numpy())
        val_loss = v_loss_total / len(val_loader.dataset)
        proba = np.concatenate(all_proba)
        y_arr = np.concatenate(all_y)
        try:
            val_auc = float(roc_auc_score(y_arr, proba))
        except ValueError:
            val_auc = float("nan")

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_auc.append(val_auc)

        if val_loss < history.best_val_loss - 1e-5:
            history.best_val_loss = val_loss
            history.best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "Treino MLP epoch.",
                extra={
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_auc": round(val_auc, 4),
                },
            )

        if epochs_without_improvement >= cfg.early_stopping_patience:
            logger.info("Early stopping disparado.", extra={"epoch": epoch})
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_dim": input_dim,
                "hidden_dims": list(cfg.hidden_dims),
                "dropout": cfg.dropout,
            },
            checkpoint_path,
        )
        logger.info("Checkpoint salvo.", extra={"path": str(checkpoint_path)})

    return model, history


def load_mlp(checkpoint_path: Path, device: str = "cpu") -> ChurnMLP:
    blob = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = ChurnMLP(
        input_dim=blob["input_dim"],
        hidden_dims=tuple(blob["hidden_dims"]),
        dropout=blob["dropout"],
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model


def predict_proba(model: ChurnMLP, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(X)).float().to(device)
        logits = model(x)
        return torch.sigmoid(logits).cpu().numpy()
