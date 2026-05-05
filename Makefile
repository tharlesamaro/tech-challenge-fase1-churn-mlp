.PHONY: help install lint format test smoke train baselines mlp api mlflow clean

PYTHON := uv run python
UVICORN := uv run uvicorn
PYTEST := uv run pytest

help:
	@echo "Targets disponíveis:"
	@echo "  install      Instala dependências com uv (cria .venv)"
	@echo "  lint         Roda ruff check"
	@echo "  format       Roda ruff format + ruff check --fix"
	@echo "  test         Roda pytest"
	@echo "  baselines    Treina baselines sklearn (DummyClassifier, LogReg, RandomForest)"
	@echo "  mlp          Treina MLP PyTorch com early stopping"
	@echo "  train        Roda baselines + MLP + comparação"
	@echo "  api          Sobe API FastAPI em http://127.0.0.1:8000"
	@echo "  mlflow       Sobe MLflow UI em http://127.0.0.1:5000"
	@echo "  clean        Remove caches"

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

test:
	$(PYTEST)

baselines:
	$(PYTHON) -m churn.training.train_baselines

mlp:
	$(PYTHON) -m churn.training.train_mlp

train: baselines mlp
	$(PYTHON) -m churn.training.evaluate

api:
	$(UVICORN) churn.api.main:app --host 0.0.0.0 --port 8000 --reload

mlflow:
	uv run mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} +
