# Plano de monitoramento

## Métricas operacionais da API

A API expõe os indicadores básicos de saúde do serviço. As latências p50, p95 e p99 do endpoint `/predict` são extraídas diretamente do middleware (header `x-process-time-ms` e logs JSON), com SLO de p95 abaixo de 200 ms. A taxa de erros 5xx tem alvo de menos de 0.5 por cento; a taxa de 4xx é informativa, mas se subir muito indica que o cliente não conhece o contrato. Throughput em RPS é acompanhado para dimensionamento. Disponibilidade é medida pelo healthcheck `/health` com meta de 99.5 por cento mensal.

## Qualidade preditiva do modelo

Em janelas rolling de 7 dias, calculamos AUC-ROC e PR-AUC sobre as predições que já têm rótulo confirmado (cliente cancelou ou não). O alerta dispara se o AUC-ROC cai abaixo de 0.78 ou se o PR-AUC fica abaixo de 0.55. Também acompanhamos a distribuição da probabilidade prevista: se a média ficar acima de 0.6 ou abaixo de 0.05, ou se o percentual de previsões positivas variar mais que 50 por cento em relação ao baseline, é sinal de algo estranho na entrada ou no modelo.

## Drift de entrada

Para variáveis numéricas como tenure, MonthlyCharges e TotalCharges, calculamos PSI comparando a distribuição atual com a do conjunto de treino. PSI acima de 0.1 gera warning, acima de 0.25 dispara alert. Para as categóricas (Contract, PaymentMethod, InternetService) usamos KL-divergence com o mesmo padrão. Se mais de 1 por cento das amostras chegarem com categoria fora do vocabulário (OOV), abrimos um ticket para ajustar o pipeline.

## Severidade dos alertas

Tratamos como P1 quando a API cai ou quando o healthcheck falha três vezes seguidas; nesse caso o alerta vai para PagerDuty e para o canal de oncall no Slack. P2 cobre degradação séria de qualidade preditiva (AUC abaixo de 0.75 ou PSI acima de 0.25 em feature chave); vai para o canal de ML alerts e por email para o time de DS. P3 é latência p95 acima de 200 ms por mais de 15 minutos. P4 fica reservado para schema break, com mais de 1 por cento de OOV; é tratado como ticket diário e não acorda ninguém.

## Playbook de resposta

Quando o AUC despenca abaixo de 0.75, o primeiro passo é confirmar se temos volume suficiente de rótulos novos (pelo menos 500 cancelamentos confirmados na janela). Em seguida comparamos o PSI das features de entrada com o baseline. Se o PSI estiver alto, o caminho é disparar retreino com janela mais recente, em geral 90 dias. Se o PSI estiver normal, a hipótese muda e investigamos junto com o time comercial se houve mudança de processo (por exemplo uma campanha agressiva enviesando os rótulos). Em qualquer cenário comunicamos os stakeholders em até duas horas.

Se a API estiver fora do ar, conferimos healthcheck e logs do container, fazemos rollback para a imagem anterior conhecida boa, e validamos se os artefatos em `models/` foram sobrescritos por algum job ruim. Postmortem em 48 horas.

Quando detectamos drift relevante (PSI maior que 0.25), identificamos as features afetadas no dashboard, investigamos com produto e dados se houve mudança real (lançamento de plano, expansão para uma nova região), e decidimos entre aceitar o drift e retreinar ou bloquear predições para o subgrupo afetado enquanto retreinamos.

## Dashboards e auditoria

A visualização operacional fica em Grafana ou Looker, com painéis para latência, erros, distribuição de probabilidade prevista e PSI. O histórico de experimentos e a comparação entre versões de modelo fica no MLflow UI. A cada três meses fazemos uma auditoria de fairness avaliando TPR e FPR por gênero e por SeniorCitizen. Cada deploy registra modelo e dataset hash no MLflow para rastreabilidade.
