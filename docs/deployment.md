# Arquitetura de deploy

A escolha foi servir o modelo em tempo real, via API REST, com a possibilidade de complementar com um job batch quando precisar reprocessar a base toda. A justificativa é direta: a equipe de retenção quer atuar assim que um sinal de risco aparece em uma interação de suporte ou call-center, então um modelo que responde só uma vez por dia atrasaria demais a ação. Ao mesmo tempo o volume é baixo o suficiente para rodar tudo em CPU, sem precisar de GPU em produção, o que mantém o custo controlado.

A aplicação é um servidor FastAPI rodando atrás do uvicorn, com middleware que registra latência e request id em formato JSON. Quando a aplicação sobe, o lifespan do FastAPI carrega o preprocessor (joblib) e o checkpoint da MLP (PyTorch), além do metadata.json que traz o threshold de decisão e o hash do dataset usado no treino. O endpoint `/predict` recebe o JSON do cliente, valida com Pydantic, transforma com o preprocessor e devolve a probabilidade junto com a classe e o threshold. O endpoint `/health` é usado pelo orquestrador para liveness e readiness.

O empacotamento é um Dockerfile multi-stage que usa o uv para instalar dependências em uma imagem builder e copia o virtualenv para a imagem final, baseada em python:3.11-slim. A imagem final fica abaixo de 800 MB com PyTorch CPU. As variáveis de ambiente principais são `CHURN_LOG_LEVEL` para controle do nível de log e `MLFLOW_TRACKING_URI` se quisermos apontar para um servidor MLflow remoto.

O destino de produção desta entrega não inclui deploy em nuvem, mas a imagem está pronta para rodar em ECS Fargate na AWS, em Cloud Run no GCP ou em Container Apps no Azure. O modelo pode ser distribuído junto com a imagem (como está hoje) ou puxado de um bucket no startup, dependendo da política de versionamento.

A meta operacional é manter o p95 de uma chamada single ao endpoint de predição abaixo de 200 ms. Em testes locais um único worker uvicorn cobre cerca de 200 RPS em laptop, então escalonar horizontalmente cobre volumes maiores sem mudar o código.

O pipeline batch é um complemento, não substituto. Ele usa exatamente o mesmo `predict_one` carregado pela API, só que sobre o CSV completo extraído do CRM. Isso garante consistência entre as duas formas de inferência. A vantagem é poder gerar um snapshot diário ou semanal de toda a base; o trade-off é latência D-1 para os clientes que só aparecem nesse processo.
