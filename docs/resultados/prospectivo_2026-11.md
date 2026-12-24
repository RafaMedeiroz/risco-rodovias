# Conferência prospectiva: 2026-11

Gerado por `risco report` a partir de `risco verify`. A previsão foi publicada com dados até 2026-10-31 e conferida com dados até 2026-11-30. Nada no modelo foi ajustado depois de ver este mês.

Grade inteira do mês, sem amostragem: 6.307.200 células. 87 acidentes com vítima aconteceram em trechos sem histórico, que nenhuma previsão cobria, e não entram nas métricas. Os baselines usam o retrato do mês recalculado com o arquivo novo, que traz alguns registros tardios de meses anteriores; as previsões dos modelos são as arquivadas.

## Acidente com vítima

5.048 células com o evento.

| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração | Top 10%, IC 95% |
|---|---|---|---|---|---|---|
| Histórico do trecho, 12 meses | 0,0082 | 19,2% | 43,3% | 55,7% | 1,04 | 54,1% a 57,0% |
| Histórico do trecho na janela, 12 meses | 0,0073 | 19,2% | 39,8% | 48,1% | 1,05 | 46,3% a 49,5% |
| Histórico do trecho na janela, 36 meses | 0,0089 | 20,2% | 43,6% | 54,7% | 1,03 | 53,1% a 56,3% |
| **Modelo publicado em 2026-12-24 12:01 UTC** | 0,0111 | 21,2% | 47,1% | 59,9% | 1,05 | 58,4% a 61,3% |
| **Modelo publicado em 2026-12-24 18:42 UTC** | 0,0111 | 21,5% | 46,8% | 60,1% | 1,03 | 58,5% a 61,6% |

Modelo publicado em 2026-12-24 12:01 UTC contra o melhor baseline (Histórico do trecho, 12 meses), no top 10%: +3,4 a +5,3 pontos percentuais (IC 95% da diferença, pareado).

Modelo publicado em 2026-12-24 18:42 UTC contra o melhor baseline (Histórico do trecho, 12 meses), no top 10%: +3,5 a +5,4 pontos percentuais (IC 95% da diferença, pareado).

## Acidente grave ou fatal

1.610 células com o evento.

| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração | Top 10%, IC 95% |
|---|---|---|---|---|---|---|
| Histórico de graves do trecho, 36 meses | 0,0016 | 14,0% | 33,5% | 46,0% | 1,07 | 43,5% a 48,9% |
| Histórico de graves do trecho na janela, 36 meses | 0,0012 | 12,4% | 29,1% | 38,7% | 1,09 | 36,1% a 41,5% |
| Histórico com vítima na janela, 36 meses, convertido | 0,0016 | 14,2% | 34,6% | 47,1% | 1,06 | 44,7% a 49,8% |
| **Modelo publicado em 2026-12-24 12:01 UTC** | 0,0023 | 15,7% | 38,6% | 51,1% | 1,09 | 48,5% a 54,0% |
| **Modelo publicado em 2026-12-24 18:42 UTC** | 0,0022 | 15,6% | 38,0% | 51,7% | 1,09 | 48,8% a 54,6% |

Modelo publicado em 2026-12-24 12:01 UTC contra o melhor baseline (Histórico com vítima na janela, 36 meses, convertido), no top 10%: +2,5 a +5,9 pontos percentuais (IC 95% da diferença, pareado).

Modelo publicado em 2026-12-24 18:42 UTC contra o melhor baseline (Histórico com vítima na janela, 36 meses, convertido), no top 10%: +2,7 a +6,6 pontos percentuais (IC 95% da diferença, pareado).
