# ML Canvas

## Proposta de valor

Identificar com antecedência os clientes da operadora que estão com risco alto de cancelar o serviço, para que o time de retenção consiga atuar antes que o cliente saia. Com isso a empresa reduz a receita perdida e diminui o custo de aquisição necessário para repor a base.

## Stakeholders

A diretoria comercial é o sponsor principal e quer ver redução do churn anual e aumento do LTV. O time de retenção (CRM) é o consumidor direto da predição: precisa receber a lista priorizada todo dia para acionar campanhas. Customer Success usa os drivers para entender porque os clientes saem e propor melhorias de produto. O time de engenharia de dados garante que o pipeline rode todo dia de forma reprodutível, e Compliance/LGPD acompanha o uso de dados pessoais.

## Fontes de dados

A base inicial é o Telco Customer Churn da IBM, com 7043 clientes e 20 features tabulares. Em produção, os mesmos atributos viriam do CRM, do sistema de billing e dos logs de uso de serviços.

## Predição

Classificação binária. A saída é uma probabilidade entre 0 e 1, junto com a classe (cancela ou não) usando um threshold otimizado por custo de negócio em vez do default de 0.5.

## Decisões suportadas

A principal decisão é acionar uma campanha de retenção sempre que a probabilidade prevista ficar acima do threshold. Em uma fase futura, é possível combinar com o LTV para priorizar os clientes mais valiosos dentro da fila de risco.

## Métricas

Do lado técnico, monitoramos AUC-ROC para a qualidade geral do ranqueamento, PR-AUC porque é mais informativa em base desbalanceada, e F1, precision e recall na operação no threshold escolhido. Do lado de negócio, a métrica que de fato importa é o custo total esperado, calculado como o número de falsos negativos vezes o custo de perder um cliente (estimado em 100) somado ao número de falsos positivos vezes o custo de uma campanha desnecessária (estimado em 10). Como acompanhamento de impacto, estimamos também o churn rate evitado pela coorte tratada via uplift.

## SLOs

A latência p95 de uma chamada single ao endpoint de predição deve ficar abaixo de 200 ms. A disponibilidade da API tem meta de 99.5 por cento mensal. O AUC-ROC em produção, calculado em janela de 7 dias com rótulos confirmados, deve se manter acima de 0.80. Para drift, o PSI das features chave precisa ficar abaixo de 0.2. O modelo é considerado fora de validade se passar de um mês sem retreino ou se o PSI ultrapassar 0.25.

## Restrições

Os dados pessoais não trafegam sem anonimização, em respeito à LGPD. A inferência roda em CPU nesta fase, sem GPU em produção. A janela de retreino considera o histórico dos últimos 12 a 24 meses.

## Riscos

Existe risco de viés por gênero e faixa etária, principalmente porque a feature SeniorCitizen é proxy etário binário. O concept drift é uma preocupação real porque mudanças de portfólio comercial alteram o comportamento dos clientes. Por fim, há um risco menor de vazamento de dados, já que TotalCharges é aproximadamente o produto de tenure por MonthlyCharges, o que cria redundância parcial.
