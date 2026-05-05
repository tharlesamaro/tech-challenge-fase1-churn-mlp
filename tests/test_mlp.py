"""Testes da rede neural (PyTorch)."""

from __future__ import annotations

import numpy as np
import torch

from churn.config import MLPConfig
from churn.models.mlp import ChurnMLP, train_mlp


def test_forward_pass_shape() -> None:
    model = ChurnMLP(input_dim=10, hidden_dims=(16, 8), dropout=0.1)
    x = torch.randn(4, 10)
    out = model(x)
    assert out.shape == (4,)


def test_training_reduces_loss_on_separable_data() -> None:
    rng = np.random.default_rng(0)
    n, d = 256, 6
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    cfg = MLPConfig(hidden_dims=(16,), max_epochs=20, early_stopping_patience=20, batch_size=32)
    _, history = train_mlp(X, y, X, y, cfg=cfg)
    assert history.train_loss[-1] < history.train_loss[0]
