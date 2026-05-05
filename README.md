# Tech Challenge Fase 1: rede neural para previsão de churn

Este projeto monta um pipeline de machine learning ponta a ponta para prever quais clientes de uma operadora de telecomunicações têm maior risco de cancelar o serviço (churn). Ele segue as práticas de engenharia de ML pedidas na Fase 1 da POS TECH: EDA com ML Canvas, baselines em scikit-learn, uma rede neural MLP em PyTorch, tracking de experimentos com MLflow, API de inferência em FastAPI, testes automatizados, model card e plano de monitoramento.

## Visão geral

O dataset é o Telco Customer Churn da IBM, base pública com cerca de 7043 clientes e 20 features. O modelo central de entrega é uma MLP em PyTorch com BatchNorm, Dropout e early stopping. A comparação inclui um DummyClassifier como sanity check, uma Regressão Logística e um Random Forest, todos com class_weight balanceado. Cada experimento é registrado no MLflow com hash do dataset, parâmetros, métricas (ROC-AUC, PR-AUC, F1, precision, recall e custo de negócio) e os artefatos (modelo e preprocessor). A API expõe `/health` e `/predict`, valida a entrada com Pydantic e tem middleware de latência com logging em JSON.

## Stack

Python 3.11 com uv para gerenciar dependências e virtualenv. PyTorch para a rede neural. Scikit-Learn para o pipeline de pré-processamento e os baselines. MLflow para tracking. FastAPI mais uvicorn para servir a inferência. Pydantic v2 e Pandera para validação. Pytest e Ruff para testes e linting.

## Estrutura

`pyproject.toml` é a única fonte de verdade para dependências, configuração de ruff e pytest. O `Makefile` agrupa os alvos comuns. O código fica em `src/churn/`, organizado por responsabilidade: `data/` cuida do download, schema e split do dataset; `features/` tem o pipeline de pré-processamento (ColumnTransformer); `models/` traz o catálogo de baselines e a rede MLP em PyTorch; `training/` reúne os scripts de treino, métricas, validação cruzada e a comparação final; `tracking/` agrupa helpers do MLflow; `api/` é a aplicação FastAPI com schemas, predictor e middleware. Os testes ficam em `tests/` cobrindo schema, pipeline ponta a ponta, MLP e API. Os notebooks estão em `notebooks/` (a EDA é o `01_eda.ipynb`). A documentação fica em `docs/` (ml_canvas, model_card, deployment, monitoring).

## Setup

Pré-requisitos: Python 3.11 e o uv. Se não tiver o uv instalado, use `curl -LsSf https://astral.sh/uv/install.sh | sh`. Em seguida, com o repositório clonado, basta rodar `make install`, que executa `uv sync --extra dev` por baixo.

## Como rodar

O alvo `make train` faz o pipeline completo: baixa o dataset (se não estiver em `data/raw/`), treina os baselines e a MLP, e gera a tabela comparativa em `models/comparison.md`. Para executar passo a passo, use `make baselines` e depois `make mlp`. Para subir a API local em http://127.0.0.1:8000 com docs em `/docs`, rode `make api`. Para abrir a UI do MLflow em http://127.0.0.1:5000, use `make mlflow`.

## API

O endpoint `GET /health` retorna o status do serviço, se o modelo está carregado e qual é a versão. O `POST /predict` recebe o JSON com as features do cliente (mesmas colunas usadas no treino), valida com Pydantic e devolve a probabilidade de churn, a classe predita usando o threshold otimizado por custo, o threshold em si e a versão do modelo. Há um exemplo pronto em `tests/fixtures/sample_request.json` que pode ser usado com `curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @tests/fixtures/sample_request.json`.

## MLflow

O backend de tracking é o filesystem local em `./mlruns/`. O experimento se chama `churn-prediction` e tem um run para cada baseline (`baseline-dummy`, `baseline-logreg`, `baseline-random_forest`), um para a MLP (`mlp-pytorch`) e um para a comparação final (`comparison`).

## Testes e linting

`make lint` roda `ruff check`. `make format` aplica `ruff format` e depois `ruff check --fix`. `make test` executa o pytest. Os 10 testes cobrem schema (pandera), pipeline end-to-end com sklearn e PyTorch (smoke), MLP (forward pass e redução de loss em dados separáveis) e a API (health, validação Pydantic e fluxo de status 503/200).

## Resultados

Os três modelos com sinal real ficaram empatados em ROC-AUC perto de 0,84 no test set. A Regressão Logística terminou com o menor custo total (5390), operando em threshold 0,10 com recall de 99,6 por cento. A MLP em PyTorch chegou a ROC-AUC 0,843 com recall 95 por cento e threshold 0,25, e tem precision maior que a LogReg, o que se traduz em cerca de 70 por cento menos falsos positivos no mesmo ponto de operação. O Random Forest ficou logo atrás, com a maior PR-AUC e a maior precision dentre os três. O DummyClassifier serve como referência mínima, com o pior custo da comparação. A tabela exata é regenerada em `models/comparison.md` toda vez que `make train` roda. A otimização de threshold por custo (FN custa 100, FP custa 10) reduziu cerca de 30 por cento do custo total em relação ao threshold default 0,5.

## Documentação

Em `docs/` ficam os documentos exigidos. O `ml_canvas.md` tem a proposta de valor, stakeholders, métricas e SLOs. O `model_card.md` descreve o modelo, dados, performance, vieses, limitações e cenários de falha. O `deployment.md` justifica a escolha de servir em tempo real com complemento batch. O `monitoring.md` lista as métricas, severidades e o playbook de resposta.

## Boas práticas garantidas

Seeds fixados em numpy, torch, random e PYTHONHASHSEED. Validação cruzada estratificada de 5 folds nos baselines. Logging estruturado em JSON, sem `print()` em qualquer parte do código. Linting com ruff sem erros. 10 testes pytest cobrindo schema, smoke, MLP e API. Model Card completo com limitações, vieses e cenários de falha. `pyproject.toml` como única fonte de verdade.

## Licença

Atividade acadêmica da POS TECH, Tech Challenge Fase 1.
