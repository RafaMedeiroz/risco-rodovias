# Resultados

Gerado por `risco report` a partir do treino de 2026-12-24. Não edite à mão: rode o comando de novo.

Treino de 2018-01-01 a 2023-12-31; validação em 2024; teste em 2025; 2026-01-01 a 2026-10-31 à parte. 33 features.

Intervalos de 95% por bootstrap de trechos (200 réplicas): cada réplica sorteia trechos inteiros, porque as células de um mesmo trecho se parecem. A última coluna é a diferença de cada linha para o modelo, calculada réplica a réplica; se o intervalo não inclui zero, a diferença é distinguível do ruído.

## Acidente com vítima

### 2025-01-01 a 2025-12-31

| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração | Top 10%, IC 95% | Diferença para o modelo no top 10% (p.p.), IC 95% |
|---|---|---|---|---|---|---|---|
| Histórico do trecho, 12 meses | 0,0075 | 17,8% | 41,4% | 54,1% | 1,04 | 53,1% a 55,1% | -5,6 a -4,9 |
| Histórico do trecho na janela, 12 meses | 0,0068 | 18,0% | 38,5% | 47,3% | 1,04 | 46,3% a 48,4% | -12,4 a -11,6 |
| Histórico do trecho na janela, 36 meses | 0,0084 | 19,4% | 42,6% | 54,1% | 1,01 | 53,1% a 55,1% | -5,5 a -4,9 |
| Regressão logística, mesmas features | 0,0095 | 19,8% | 45,0% | 58,6% | 0,92 | 57,7% a 59,4% | -1,0 a -0,6 |
| Modelo sem horário nem calendário | 0,0083 | 18,0% | 43,3% | 57,2% | 1,08 | 56,3% a 58,1% | -2,4 a -1,9 |
| Modelo sem os km vizinhos | 0,0102 | 20,4% | 45,5% | 59,1% | 1,03 | 58,3% a 60,1% | -0,4 a -0,1 |
| Modelo sem horário, calendário nem vizinhos | 0,0083 | 18,0% | 43,1% | 57,1% | 1,06 | 56,2% a 58,0% | -2,5 a -2,0 |
| Modelo antes da recalibração | 0,0102 | 20,4% | 45,7% | 59,4% | 1,05 |  |  |
| **Modelo** | 0,0102 | 20,4% | 45,7% | 59,4% | 1,03 | 58,5% a 60,2% |  |

### 2026-01-01 a 2026-10-31

| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração |
|---|---|---|---|---|---|
| Histórico do trecho, 12 meses | 0,0075 | 18,0% | 41,6% | 54,3% | 1,04 |
| Histórico do trecho na janela, 12 meses | 0,0067 | 18,2% | 38,6% | 47,0% | 1,05 |
| Histórico do trecho na janela, 36 meses | 0,0082 | 19,2% | 42,1% | 54,0% | 1,03 |
| Regressão logística, mesmas features | 0,0093 | 19,6% | 44,7% | 58,4% | 0,92 |
| Modelo sem horário nem calendário | 0,0082 | 18,3% | 43,0% | 57,1% | 1,08 |
| Modelo sem os km vizinhos | 0,0100 | 20,5% | 45,0% | 58,7% | 1,02 |
| Modelo sem horário, calendário nem vizinhos | 0,0082 | 18,3% | 42,7% | 56,6% | 1,05 |
| Modelo antes da recalibração | 0,0101 | 20,4% | 45,4% | 59,1% | 1,05 |
| **Modelo** | 0,0101 | 20,4% | 45,4% | 59,1% | 1,03 |

![Captura no top 10%](captura_top10_vitima.png)

![Calibração por faixa de risco](calibracao_vitima.png)

Pseudo-contador dos baselines, escolhido na validação: Histórico do trecho, 12 meses: 562, Histórico do trecho na janela, 12 meses: 316, Histórico do trecho na janela, 36 meses: 562. Nenhum na borda da grade.

Busca de hiperparâmetros (`risco tune`), as cinco melhores configurações:

| Log loss (validação) | Precisão média | Top 10% | Árvores | Configuração |
|---|---|---|---|---|
| 0,005815 | 0,01051 | 59,2% | 139 | num_leaves=63, min_child_samples=1000, feature_fraction=0.8, bagging_fraction=1, lambda_l2=10 |
| 0,005816 | 0,01098 | 59,1% | 148 | num_leaves=63, min_child_samples=100, feature_fraction=0.5, bagging_fraction=1, lambda_l2=100 |
| 0,005816 | 0,01078 | 59,1% | 124 | num_leaves=63, min_child_samples=20, feature_fraction=0.5, bagging_fraction=0.8, lambda_l2=100 |
| 0,005821 | 0,01046 | 59,1% | 236 | num_leaves=15, min_child_samples=1000, feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=1 |
| 0,005825 | 0,01063 | 59,1% | 80 | num_leaves=63, min_child_samples=100, feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=10 **(em uso)** |

## Acidente grave ou fatal

### 2025-01-01 a 2025-12-31

| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração | Top 10%, IC 95% | Diferença para o modelo no top 10% (p.p.), IC 95% |
|---|---|---|---|---|---|---|---|
| Histórico de graves do trecho, 36 meses | 0,0016 | 13,7% | 33,3% | 44,9% | 1,01 | 43,7% a 46,2% | -7,1 a -6,1 |
| Histórico de graves do trecho na janela, 36 meses | 0,0013 | 12,7% | 29,3% | 37,4% | 1,03 | 36,2% a 38,4% | -14,7 a -13,5 |
| Histórico com vítima na janela, 36 meses, convertido | 0,0017 | 14,3% | 34,0% | 45,3% | 1,00 | 44,2% a 46,2% | -6,8 a -5,6 |
| Modelo de acidente com vítima, convertido | 0,0021 | 14,9% | 36,7% | 50,3% | 1,02 | 49,4% a 51,3% | -1,5 a -0,8 |
| Regressão logística, mesmas features | 0,0021 | 15,0% | 36,4% | 50,4% | 1,02 | 49,4% a 51,3% | -1,4 a -0,7 |
| Modelo antes da recalibração | 0,0023 | 15,5% | 37,7% | 51,4% | 1,03 |  |  |
| **Modelo** | 0,0023 | 15,5% | 37,7% | 51,4% | 1,03 | 50,5% a 52,4% |  |

### 2026-01-01 a 2026-10-31

| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração |
|---|---|---|---|---|---|
| Histórico de graves do trecho, 36 meses | 0,0015 | 12,7% | 31,5% | 43,8% | 1,03 |
| Histórico de graves do trecho na janela, 36 meses | 0,0012 | 12,0% | 28,1% | 36,5% | 1,05 |
| Histórico com vítima na janela, 36 meses, convertido | 0,0015 | 13,1% | 32,8% | 45,1% | 1,02 |
| Modelo de acidente com vítima, convertido | 0,0019 | 14,2% | 35,6% | 49,2% | 1,03 |
| Regressão logística, mesmas features | 0,0019 | 14,1% | 35,6% | 49,5% | 1,03 |
| Modelo antes da recalibração | 0,0021 | 14,8% | 36,5% | 50,1% | 1,03 |
| **Modelo** | 0,0021 | 14,8% | 36,5% | 50,1% | 1,03 |

![Captura no top 10%](captura_top10_grave.png)

![Calibração por faixa de risco](calibracao_grave.png)

Pseudo-contador dos baselines, escolhido na validação: Histórico de graves do trecho, 36 meses: 1778, Histórico de graves do trecho na janela, 36 meses: 1778, Histórico com vítima na janela, 36 meses, convertido: 562. Nenhum na borda da grade.

Busca de hiperparâmetros (`risco tune`), as cinco melhores configurações:

| Log loss (validação) | Precisão média | Top 10% | Árvores | Configuração |
|---|---|---|---|---|
| 0,002320 | 0,00218 | 50,6% | 254 | num_leaves=63, min_child_samples=20, feature_fraction=0.5, bagging_fraction=0.8, lambda_l2=100 |
| 0,002320 | 0,00222 | 50,5% | 222 | num_leaves=63, min_child_samples=100, feature_fraction=0.5, bagging_fraction=1, lambda_l2=100 |
| 0,002321 | 0,00215 | 50,5% | 169 | num_leaves=63, min_child_samples=1000, feature_fraction=0.8, bagging_fraction=1, lambda_l2=10 |
| 0,002322 | 0,00222 | 50,4% | 475 | num_leaves=15, min_child_samples=1000, feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=1 |
| 0,002322 | 0,00215 | 50,7% | 123 | num_leaves=127, min_child_samples=300, feature_fraction=0.5, bagging_fraction=1, lambda_l2=1 |
