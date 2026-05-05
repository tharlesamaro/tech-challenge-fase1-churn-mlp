# Model Card

## Identificação

Modelo `churn-mlp-pytorch`, versão 0.1.0, treinado em maio de 2026 pelo grupo do Tech Challenge Fase 1 da POS TECH. É um Multi-Layer Perceptron implementado em PyTorch para classificação binária de risco de churn.

## Arquitetura

A rede tem três camadas ocultas com 128, 64 e 32 unidades. Cada camada usa BatchNorm seguida de ReLU e Dropout de 0.3. A saída é um único logit que passa por sigmoid no momento da inferência. A função de custo é BCEWithLogitsLoss com pos_weight calculado pela razão entre a contagem da classe negativa e da positiva, o que compensa o desbalanceamento da base. O otimizador é o Adam com learning rate 1e-3 e weight_decay 1e-5. O treinamento usa early stopping com paciência de 15 épocas sobre a val_loss.

O pré-processamento é um ColumnTransformer do sklearn que aplica StandardScaler nas variáveis numéricas e OneHotEncoder nas categóricas, o mesmo objeto serializado e usado em produção pela API.

## Uso pretendido

O modelo é usado pela equipe de retenção via API REST para estimar a probabilidade de cancelamento de clientes residenciais de telecom. Não deve ser usado para decisões automatizadas sem revisão humana, nem para clientes corporativos, nem em mercados muito diferentes daquele do dataset original.

## Dados de treinamento

A fonte é o Telco Customer Churn da IBM, base pública com 7043 linhas e 20 features. A taxa de churn é de aproximadamente 26.5 por cento. O split é estratificado pelo target em 70 por cento para treino, 15 por cento para validação e 15 por cento para teste, com seed 42. Nos baselines também é feita validação cruzada estratificada com 5 folds.

## Avaliação

Os resultados no conjunto de teste, com threshold otimizado por custo de negócio, ficaram bem próximos entre os modelos com sinal real. A Logistic Regression atingiu ROC-AUC de 0.849 com recall de 99.6 por cento operando em threshold 0.10, e foi quem teve o menor custo total. A MLP em PyTorch chegou a ROC-AUC 0.843 com recall 95 por cento e threshold 0.25, com precision maior que a LogReg. O Random Forest ficou em ROC-AUC 0.842 com a melhor PR-AUC (0.644) e a maior precision (0.439). O DummyClassifier serve como sanity check e prevê apenas a classe majoritária ou empurra todos para positivo (depende do threshold), tendo o pior custo da comparação. A tabela exata é gerada em `models/comparison.md` ao rodar `make train`.

## Trade-off de custo

Como o custo de perder um cliente é dez vezes maior que o de oferecer uma campanha de retenção desnecessária, o threshold default de 0.5 quase nunca é o melhor. Na prática a otimização empurra o threshold para a faixa de 0.10 a 0.30 dependendo do modelo, o que leva o recall para perto de 95 por cento e aceita uma precision moderada. Esse perfil casa com o time de retenção que tem capacidade de tratar uma fila grande, mas não toleraria perder clientes silenciosamente.

## Limitações

A base é estática e não captura sazonalidade nem mudanças recentes de comportamento. Faltam features comportamentais ricas como uso de dados, NPS, número de contatos com o suporte, que provavelmente teriam sinal forte. A feature TotalCharges é praticamente uma função de tenure e MonthlyCharges, então existe redundância parcial que pode mascarar o ganho real do MLP. Por fim, o modelo foi treinado em distribuição de mercado norte-americano e pode não generalizar para outros perfis sem retreino.

## Vieses

A feature `gender` está presente na base e é usada pelo modelo. Recomenda-se monitorar paridade de TPR e FPR entre subgrupos. A feature `SeniorCitizen` funciona como proxy etário binário e pode gerar disparate impact. Cliente em `Electronic check` tende a ter churn maior, mas isso pode refletir um viés socioeconômico subjacente, e o modelo herda esse viés.

## Cenários de falha

Se a distribuição da entrada mudar (PSI maior que 0.25 em features como MonthlyCharges ou Contract), o modelo precisa ser retreinado e o time deve ser alertado. Se a API receber uma categoria nova (por exemplo um Contract trimestral), o OneHotEncoder está configurado com `handle_unknown='ignore'`, mas é bom rastrear a frequência dessas categorias OOV. Se os artefatos não estiverem presentes, o endpoint `/predict` retorna 503 e o `/health` indica `model_loaded: false`. Latência p95 acima de 200 ms é um sinal para investigar cold start ou contenção. Distribuição da probabilidade colapsada (sempre próxima de 0 ou de 1) é indício de degradação e pede inspeção dos pesos.

## Considerações éticas

O modelo apoia decisão comercial e não pode ser usado para discriminar oferta de serviço. Recomenda-se auditoria semestral de fairness por gênero e por SeniorCitizen.

## Manutenção

O retreino padrão é mensal, ou disparado por drift quando o PSI passa de 0.25 em alguma feature relevante. Cada experimento fica versionado no MLflow com hash do dataset registrado, o que permite rollback simples para uma versão anterior.
