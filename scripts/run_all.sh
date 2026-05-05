#!/usr/bin/env bash
# Pipeline completo: download → baselines → MLP → comparação.
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync --extra dev
uv run python -m churn.data.download
uv run python -m churn.training.train_baselines
uv run python -m churn.training.train_mlp
uv run python -m churn.training.evaluate
echo "Pipeline concluído. Veja models/comparison.md e mlruns/."
