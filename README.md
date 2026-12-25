# risco-rodovias

Risco de acidentes nas rodovias federais brasileiras, por trecho de 1 km e faixa de horário, a partir dos dados abertos da Polícia Rodoviária Federal. São duas previsões: acidente com vítima e acidente grave ou fatal. O resultado é lido por rodovia, em um mapa de corredores.

O projeto é um pipeline de dados completo, da ingestão ao modelo: baixa os boletins de acidente da PRF, trata e valida, monta a tabela de modelagem sem vazamento de informação do futuro, treina os modelos, compara com o que se faria sem modelo, publica a previsão do mês seguinte e a guarda para ser conferida quando o mês chegar.

![Mapa dos corredores: cada rodovia federal é uma linha, mais escura e grossa onde a taxa por km é maior](docs/img/mapa_visao_geral.jpg)

## O problema

As rodovias federais registraram 72 mil acidentes e 6 mil mortes em 2025. Quem decide onde pôr viatura, ambulância ou sinalização costuma trabalhar com mapas de "pontos críticos": os trechos que mais tiveram acidente no passado. Esse mapa é estático. Ele não diferencia a terça de manhã do sábado à noite, nem um trecho que piorou nos últimos meses de um que melhorou. E, por ser feito de pontos, esconde o que quem dirige sabe: há rodovia que é perigosa do começo ao fim, não só no quilômetro exato onde alguém bateu.

Este projeto responde a uma pergunta específica: **neste trecho, nesta janela de 6 horas deste dia, qual a chance de haver acidente com vítima?** A uma segunda, porque um acidente com ferido leve e um com morte não pesam igual: **qual a chance de haver acidente grave ou fatal?** E a uma terceira, na hora de mostrar: **quais rodovias são perigosas inteiras, e quais têm pontos críticos?**

## O mapa: a rodovia como unidade

`reports/mapa_corredores_AAAA-MM.html` é um arquivo só, com os dados embutidos. A unidade dele é o **corredor**: a rodovia dentro de um estado (BR-251/MG) ou a rodovia inteira (BR-251), desenhada como linha contínua. O trecho de 1 km continua existindo, como detalhe.

Como ler:

- **Cor e espessura da linha** mostram quantas vezes a taxa por km do corredor supera a de toda a malha federal. Os controles trocam a gravidade (com vítima, grave ou fatal, mortes), o período (12 meses, 36 meses ou a previsão do modelo para o mês seguinte) e a unidade (rodovia por UF ou rodovia inteira).
- **"Perfil ao longo do km"** troca a cor única do corredor pela média móvel de 11 km: o trecho escuro é o ponto crítico; a linha escura de ponta a ponta é a rodovia inteira perigosa. Ao aproximar, cada quilômetro aparece como uma conta sobre a linha.
- **O ranking** ao lado lista os corredores pela taxa por 100 km, pelo total, pela letalidade ou pela concentração, com filtro por UF. Cada linha diz o padrão do corredor e se os últimos 12 meses pioraram ou melhoraram.
- **Clicar em um corredor** abre o perfil longitudinal (como um perfil de altimetria, com os picos nomeados pelo município), a matriz dia da semana × janela de 6 horas e a comparação lado a lado com outro corredor.

![Perfil da BR-251/MG: mortes por km, picos em Salinas e Francisco Sá, e a matriz de dia e horário](docs/img/mapa_br251_mg.jpg)

![BR-116 inteira, do Ceará ao Rio Grande do Sul, na previsão de acidentes graves do mês seguinte](docs/img/mapa_br116_previsao.jpg)

Tudo o que o mapa mostra é calculado no pipeline, em três tabelas gold ([corridors.py](src/risco_rodovias/corridors.py)); o HTML só desenha.

| Tabela | O que tem |
|---|---|
| `corridor_km` | Uma linha por quilômetro do corredor, inclusive os que nunca tiveram acidente: traçado limpo, contagens de 12 e 36 meses, previsão do mês e a média móvel ao longo do km |
| `corridors` | Uma linha por corredor, nos dois níveis: mortes, acidentes graves e com vítima por 100 km por ano, participação de graves, mortes por 100 acidentes, previsão do mês, tendência e concentração |
| `corridor_time_matrix` | Dia da semana × janela de 6 h, no histórico de 36 meses e na previsão |

**Tendência** compara os últimos 12 meses com os 12 anteriores e só vira "alta" ou "queda" quando a diferença passa de 1,96 desvios de uma contagem de Poisson; com menos de 20 eventos, fica "sem base".

**Concentração** é o que separa "perigosa do começo ao fim" de "tem alguns pontos críticos". O corredor é dividido em blocos de 10 km e mede-se a desigualdade (Gini) da taxa de acidentes graves entre eles. Sozinho o Gini engana: com poucos acidentes, espalhá-los ao acaso já dá um Gini alto. Então o índice desconta o Gini que o mesmo número de acidentes teria se caísse em quilômetros sorteados: 0 quer dizer "tão espalhado quanto o acaso permite", 1 quer dizer "tudo em um bloco". Dos 173 corredores com base para classificar (50 km e 30 acidentes graves em 36 meses), um terço fica em cada padrão: 53 de ponta a ponta, 68 mistos e 52 de pontos críticos.

### O caso da BR-251

A BR-251 em Minas, entre Montes Claros e o entroncamento com a BR-116 (km 194 a 525), tem fama de ser perigosa inteira. O que os dados de novembro de 2023 a outubro de 2026 dizem dos 332 km registrados:

- **A fama se confirma no formato do risco.** Nenhum bloco de 10 km passou os 36 meses sem acidente grave, 74% da extensão está acima da mediana nacional, e o índice de concentração é 0,28: mais espalhado que 73% dos corredores classificáveis. Ela entra no terço "de ponta a ponta", mas perto do limite (0,30), porque tem dois picos sobre um piso alto: Francisco Sá (km 470) e Salinas (km 329). Metade dos acidentes graves está em 23% da extensão.
- **O que a distingue é a letalidade, não a quantidade.** São 170 mortes em 36 meses: 17,1 por 100 km por ano, 1,9 vezes a média da malha, 23ª entre os 193 corredores com mais de 50 km. Em acidentes com vítima por km ela fica **abaixo** da média (0,7 vezes). A diferença é o que acontece quando há acidente: 50% deles são graves ou fatais (malha: 33%) e são 26 mortes a cada 100 acidentes com vítima (malha: 10), a 15ª maior letalidade entre os 152 corredores com pelo menos 100 acidentes.
- **Não está piorando nem melhorando**: 101 acidentes graves nos 12 meses anteriores, 101 nos últimos 12.
- **Por quilômetro, não é a pior do país.** As primeiras do ranking de mortes por 100 km são corredores de muito tráfego: BR-381/SP, BR-101/PE, BR-040/RJ. Sem dado de volume de tráfego não dá para dizer qual é a mais perigosa para quem passa; a letalidade e a participação de graves, que não dependem tanto do volume, são o que coloca a BR-251/MG entre as piores.

### Limites do mapa

- **Tudo é por quilômetro, não por veículo.** Não há dado aberto de volume de tráfego por trecho. Rodovia movimentada aparece acima de rodovia perigosa e vazia, e o mapa diz isso no cabeçalho.
- **O traçado é aproximado.** A linha liga, em ordem de km, a coordenada mediana dos acidentes de cada quilômetro, depois de descartar pontos fora do traçado e de quebrar a linha onde a quilometragem muda de lugar. Serve até a escala de município (98% dos km ficam desenhados); de perto, corta curvas. A malha oficial do DNIT (SNV) resolveria isso e está nos próximos passos.
- **A extensão é a que a PRF registra.** O corredor vai do primeiro ao último km com acidente; lacuna de mais de 20 km sem registro não conta.

O mapa anterior, de pontos, continua em `reports/mapa_risco_2026-11.html`.

## Resultado

Treino de 2018 a 2023, validação em 2024, teste em 2025; 2026 (janeiro a outubro) fica à parte. A unidade é a célula `(trecho, data, janela de 6h)`: são 74 milhões de células em 2025 e 0,08% delas tem acidente com vítima. A página [docs/resultados](docs/resultados/README.md), gerada por `risco report`, traz as mesmas tabelas para 2026 e os gráficos.

### Acidente com vítima, 2025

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

Como ler:

- **Captura no topo** é a métrica operacional. Ordenando todas as células do ano pelo risco previsto, que fração dos acidentes cai nas 1%, 5% ou 10% mais arriscadas.
- **Precisão média** resume o ranqueamento inteiro. Um sorteio valeria 0,0008.
- **Calibração** é acidentes previstos dividido por acidentes ocorridos; 1,00 é o ideal.
- **Intervalos de 95%** vêm de 200 réplicas de bootstrap que sorteiam trechos inteiros, porque as células de um mesmo trecho se parecem. A última coluna é a diferença de cada linha para o modelo, réplica a réplica: se o intervalo não inclui zero, a diferença é distinguível do ruído.

![Captura no top 10% de cada alternativa, com intervalo de 95%](docs/resultados/captura_top10_vitima.png)

O que os números dizem:

- **O modelo supera o melhor baseline em todo o ranqueamento, e a diferença não é ruído.** Nos 10% de células mais arriscadas ele concentra 59,4% dos acidentes (intervalo de 95%: 58,5% a 60,2%), contra 54,1% do melhor histórico. A diferença é de 4,9 a 5,5 pontos percentuais; em 2025 isso equivale a cerca de 3 mil acidentes com vítima a mais dentro da mesma área de cobertura. A precisão média é 21% maior. Em 2024 e em 2026 (janeiro a outubro) o top 10% se repete: 59,2% e 59,1%.
- **O ganho é real, mas modesto.** O histórico simples já leva a 54%. O modelo acrescenta 5,2 pontos percentuais no top 10% e 1,0 ponto no top 1%.
- **Uma regressão logística com as mesmas features chega perto.** Ela põe 58,6% dos acidentes no top 10%: as árvores acrescentam de 0,6 a 1,0 ponto sobre ela, e 8% de precisão média. A maior parte do que o modelo ganha do baseline vem das features, não do algoritmo.
- **De onde vêm os 5,2 pontos do top 10%.** As ablações separam: 3,0 pontos vêm de combinar melhor o histórico do próprio trecho (o modelo sem horário, calendário nem vizinhos já chega a 57,1%); 2,1 vêm de saber *quando* (de 1,9 a 2,4 no intervalo); e 0,2 vem dos quilômetros vizinhos (de 0,1 a 0,4: pequeno, mas distinguível de zero). As parcelas não somam exatamente porque os grupos se sobrepõem.
- **Na precisão média a conta é outra: o ganho é todo de saber quando.** Sem horário nem calendário o modelo fica em 0,0083, no nível do melhor baseline (0,0084); com eles vai a 0,0102. Os vizinhos não mudam a precisão média (o intervalo da diferença inclui zero). O horário reordena as células dentro dos trechos que já eram os piores, o que pesa na precisão média e no top 1%, e pesa menos em quais trechos entram no top 10%.
- **O calendário quase não contribui.** A taxa de todo o período, o histórico na mesma janela e a vizinhança respondem por 84% do ganho das árvores; a janela do dia, por 4%; o dia da semana, por 2%; fim de semana, feriados e feriadões, por 0,2% somados.
- **A probabilidade ainda sai um pouco alta.** Antes desta revisão o modelo superestimava 2025 em 8% no total, 58% no décimo de menor risco e 11% no de maior. Duas mudanças atacaram isso: a taxa de todo o período como feature, que tem o mesmo sentido em qualquer ano, e um recalibrador ajustado em 2024. Hoje são 3% no total, 27% no décimo inferior e 4% no superior (sem o recalibrador: 5%, 58% e 8%). O que sobra não é consertável com dados do passado: o universo de trechos conhecidos cresce cerca de 3% ao ano com trechos de risco baixo, o número de acidentes fica estável, e a taxa por célula cai entre o ano em que se calibra e o ano que se prevê. O modelo final é treinado até o último mês, o que encurta essa distância de um ano para um mês; quanto sobra, só a conferência prospectiva dirá.

### Acidente grave ou fatal, 2025

Acidente grave ou fatal é o que deixa pelo menos um ferido grave ou um morto: 27% dos acidentes registrados no período. O evento é três vezes mais raro que o anterior (0,027% das células de 2025), e o modelo é outro, treinado nas mesmas células com esse rótulo.

| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração | Top 10%, IC 95% | Diferença para o modelo no top 10% (p.p.), IC 95% |
|---|---|---|---|---|---|---|---|
| Histórico de graves do trecho, 36 meses | 0,0016 | 13,7% | 33,3% | 44,9% | 1,01 | 43,7% a 46,2% | -7,1 a -6,1 |
| Histórico de graves do trecho na janela, 36 meses | 0,0013 | 12,7% | 29,3% | 37,4% | 1,03 | 36,2% a 38,4% | -14,7 a -13,5 |
| Histórico com vítima na janela, 36 meses, convertido | 0,0017 | 14,3% | 34,0% | 45,3% | 1,00 | 44,2% a 46,2% | -6,8 a -5,6 |
| Modelo de acidente com vítima, convertido | 0,0021 | 14,9% | 36,7% | 50,3% | 1,02 | 49,4% a 51,3% | -1,5 a -0,8 |
| Regressão logística, mesmas features | 0,0021 | 15,0% | 36,4% | 50,4% | 1,02 | 49,4% a 51,3% | -1,4 a -0,7 |
| Modelo antes da recalibração | 0,0023 | 15,5% | 37,7% | 51,4% | 1,03 |  |  |
| **Modelo** | 0,0023 | 15,5% | 37,7% | 51,4% | 1,03 | 50,5% a 52,4% |  |

"Convertido" quer dizer multiplicado pela fração média de acidentes com vítima que são graves: é o que se obtém sem modelar gravidade nenhuma. Um sorteio valeria 0,0003 de precisão média.

O que os números dizem:

- **O modelo supera o histórico com folga.** Nos 10% de células mais arriscadas ficam 51,4% dos acidentes graves (intervalo: 50,5% a 52,4%), contra 45,3% do melhor histórico: 5,6 a 6,8 pontos a mais. A precisão média é 36% maior.
- **Quase todo esse ganho é saber onde e quando há acidente, não saber onde ele é mais grave.** O modelo de acidente com vítima, sem nenhuma informação nova, já chega a 50,3%. O modelo dedicado acrescenta de 0,8 a 1,5 ponto percentual no top 10% e 8% de precisão média (aqui o intervalo da diferença encosta no zero). É pouco, mas se repete em 2024 (50,6% contra 49,7%) e em 2026 (50,1% contra 49,2%). A regressão logística treinada no rótulo de gravidade empata com o modelo de acidente com vítima convertido (50,4%).
- **Contar só os acidentes graves do trecho é pior do que contar todos.** Acidente grave é raro demais em 1 km para o histórico dele sozinho dizer muito; o sinal mais frequente prevê melhor o evento mais raro. As features de gravidade somam 8% do ganho das árvores, a maior parte vinda dos acidentes graves nos 5 km vizinhos.
- **Gravidade é mais difícil de prever que ocorrência.** O top 10% concentra 51% dos acidentes graves e 59% dos acidentes com vítima.
- **Aqui a recalibração não ajuda.** O modelo de gravidade já saía calibrado no ano de validação; em 2025 ele superestima em 3% com ou sem o recalibrador, e o décimo de menor risco vai de 40% para 26% de excesso enquanto os décimos do meio pioram. O que sobra é a mesma deriva entre anos do outro alvo.

### O que foi testado e ficou de fora

- **Perfil do trecho por tipo de acidente.** Colisão frontal e atropelamento são os tipos mais letais: dois em cada três com vítima são graves ou fatais, contra 28% nos demais tipos. Com o histórico desses tipos como features, o top 10% do modelo de gravidade foi de 51,3% para 51,2%, com o mesmo empate em 2024 e 2026 (teste feito na versão anterior do modelo e não repetido nesta revisão). As colunas ficaram no retrato mensal e fora do modelo (`TYPE_PROFILE_FEATURES`, em [gold.py](src/risco_rodovias/gold.py)). A hipótese mais provável é que o que decide a gravidade (velocidade, tipo de veículo, uso de cinto) acontece no acidente e não deixa rastro por quilômetro.
- **Coordenada do trecho.** Era feature e saiu: é a mediana de todos os boletins do trecho, inclusive os futuros. Sem ela o top 10% de 2025 foi de 59,2% para 59,1%.
- **Outros hiperparâmetros.** A configuração do LightGBM era uma só, escolhida à mão. `risco tune` sorteou 7 alternativas (folhas, mínimo por folha, fração de features e de linhas, regularização) e as julgou pelo log loss de 2024, com metade dos negativos do treino e um quinto dos da validação para caber no tempo. A configuração em uso ficou em 5º lugar de 8 no alvo com vítima e em 6º no de gravidade; a melhor tem log loss 0,16% menor e, entre as configurações que não degeneram, o top 10% varia 0,1 ponto. Dentro dessa faixa a escolha não importa, e a configuração ficou como estava. A tabela completa está em [docs/resultados](docs/resultados/README.md).

## Validação: o que foi visto e o que não foi

Nenhuma linha de 2024 em diante entra no treino dos modelos avaliados, e nenhuma feature enxerga o futuro do mês que descreve. Mas "ano que o modelo nunca viu" seria dizer mais do que isso:

- **2024** decide quando o treino para, o pseudo-contador dos baselines, o recalibrador e a busca de hiperparâmetros.
- **2025 e 2026 (até outubro)** não decidem nada disso, mas já foram olhados para escolher features: o perfil por tipo de acidente ficou fora e a taxa de todo o período entrou depois de ver as métricas desses anos. São anos de teste usados mais de uma vez, não dados intocados.

O teste limpo é o **prospectivo**: publicar a previsão antes de o mês acontecer e conferir depois, sem poder mudar nada. O pipeline faz isso em duas peças ([prospective.py](src/risco_rodovias/prospective.py)):

1. `risco score` grava a previsão do mês seguinte em `gold.risk_scores` e a arquiva em `gold.forecasts`, com a versão do modelo, a data de publicação e até que dia iam os dados. Mês que já está nos dados é recusado.
2. `risco verify` junta a previsão arquivada com os acidentes que a PRF registrou naquele mês e mede as mesmas métricas, contra os mesmos baselines, na grade inteira do mês. Sem o dado do mês, o comando para e diz o que falta.

### Novembro de 2026, conferido

Havia duas previsões arquivadas para novembro, as duas feitas só com dados até 31 de outubro: a do modelo anterior a esta revisão e a do atual. Em 24 de dezembro a PRF já tinha republicado o arquivo de 2026 com novembro completo (6.118 boletins), e `risco verify --month 2026-11` conferiu as duas contra o que aconteceu, na grade inteira do mês (6,3 milhões de células, 5.048 com acidente com vítima, 1.610 com acidente grave). Nada foi retreinado nem ajustado depois de ver o mês.

| Novembro de 2026 | Precisão média | Top 1% | Top 5% | Top 10% | Calibração | Top 10%, IC 95% |
|---|---|---|---|---|---|---|
| **Com vítima:** melhor baseline (histórico do trecho, 12 meses) | 0,0082 | 19,2% | 43,3% | 55,7% | 1,04 | 54,1% a 57,0% |
| Com vítima: modelo anterior | 0,0111 | 21,2% | 47,1% | 59,9% | 1,05 | 58,4% a 61,3% |
| Com vítima: modelo atual | 0,0111 | 21,5% | 46,8% | 60,1% | 1,03 | 58,5% a 61,6% |
| **Grave ou fatal:** melhor baseline (histórico com vítima na janela, convertido) | 0,0016 | 14,2% | 34,6% | 47,1% | 1,06 | 44,7% a 49,8% |
| Grave ou fatal: modelo anterior | 0,0023 | 15,7% | 38,6% | 51,1% | 1,09 | 48,5% a 54,0% |
| Grave ou fatal: modelo atual | 0,0022 | 15,6% | 38,0% | 51,7% | 1,09 | 48,8% a 54,6% |

O que esse mês diz, e o que não diz:

- **O resultado de 2025 se repetiu fora da amostra.** O modelo atual pôs 60,1% dos acidentes com vítima no top 10%, contra 59,4% em 2025, e 51,7% dos graves, contra 51,4%. A vantagem sobre o melhor baseline foi de 3,5 a 5,4 pontos no alvo com vítima e de 2,7 a 6,6 no de gravidade (intervalos da diferença pareada; nenhum inclui zero).
- **O modelo atual não é melhor que o anterior em ranqueamento.** 60,1% contra 59,9% e 51,7% contra 51,1%, com intervalos que se sobrepõem quase por inteiro; na precisão média do alvo grave o anterior foi melhor (0,0023 contra 0,0022). O que a revisão mudou foi a calibração do alvo com vítima: de 5% para 3% de excesso.
- **A gravidade saiu pior calibrada do que em 2025**: os dois modelos previram 9% a mais de acidentes graves do que houve, contra 3% no ano de teste. Com 1.610 eventos em um mês, parte disso é ruído; não foi corrigido.
- **É um mês só.** Os intervalos têm 3 pontos de largura no alvo com vítima e 6 no de gravidade, cerca de duas a três vezes os de um ano inteiro.
- **"Prospectivo" aqui é em relação aos dados, não ao calendário.** As duas previsões foram geradas em 24 de dezembro, depois de novembro ter acontecido, mas sem nenhum boletim de novembro: o arquivo que estava na máquina ia até 31 de outubro. O teste completo, com a previsão publicada antes do mês, começa no próximo ciclo.
- **Os baselines levaram uma pequena vantagem.** Eles usam o retrato de novembro recalculado com o arquivo novo, que trouxe 41 boletins tardios de outubro e 18 de meses anteriores; as previsões dos modelos são as arquivadas.
- 87 acidentes com vítima de novembro aconteceram em trechos sem histórico, que nenhuma previsão cobria, e ficam fora das métricas.

A página completa, com todos os baselines, está em [docs/resultados/prospectivo_2026-11.md](docs/resultados/prospectivo_2026-11.md). Para repetir a cada mês: `uv run risco ingest --years AAAA && uv run risco bronze && uv run risco silver && uv run risco gold && uv run risco verify && uv run risco report`.

## Como funciona

```mermaid
flowchart LR
    PRF[(PRF<br/>dados abertos)] -->|ingest| L[landing<br/>CSV + manifesto]
    L -->|bronze| B[accidents_raw<br/>texto, contrato de colunas]
    B -->|silver| S[accidents<br/>tipado, validado, sem duplicata]
    B -.-> Q[accidents_quarantine<br/>com motivo]
    S -->|gold| F[segment_month_features<br/>histórico até o mês anterior]
    F --> C[cells<br/>positivos + amostra de negativos]
    C -->|train| M[2 modelos + relatório]
    F -->|score| R[risk_scores<br/>mês seguinte]
    M --> R
    R --> A[forecasts<br/>previsões arquivadas]
    S -->|corridors| K[corridor_km, corridors,<br/>corridor_time_matrix]
    R --> K
    K -->|map| H[mapa HTML]
    A -->|verify| V[previsto x ocorrido]
    S -.->|quando o mês chega| V
```

| Etapa | O que faz | Código |
|---|---|---|
| `ingest` | Lê na página da PRF o link de cada ano, baixa o arquivo, detecta republicação pelo hash, recusa resposta que não seja zip | [discovery.py](src/risco_rodovias/discovery.py), [ingest.py](src/risco_rodovias/ingest.py) |
| `bronze` | Alinha codificação, separador e nomes de coluna a um contrato; recarrega só os anos cujo arquivo mudou | [bronze.py](src/risco_rodovias/bronze.py) |
| `silver` | Tipa, valida, remove duplicatas, cria a chave do trecho; o que falha vai para quarentena, e regras com limiar param a execução se o lote for ruim | [silver.py](src/risco_rodovias/silver.py), [quality.py](src/risco_rodovias/quality.py) |
| `gold` | Dimensão de trechos, retrato mensal do histórico, calendário e tabela de modelagem; regrava só os meses a partir do primeiro que mudou | [gold.py](src/risco_rodovias/gold.py), [incremental.py](src/risco_rodovias/incremental.py) |
| `train` | Para cada alvo: baselines, regressão logística, ablações, LightGBM, recalibração, intervalos, retreino final, registro no MLflow | [model.py](src/risco_rodovias/model.py), [training.py](src/risco_rodovias/training.py) |
| `score` | Pontua todas as células do mês seguinte, de forma distribuída, e arquiva a previsão | [training.py](src/risco_rodovias/training.py) |
| `corridors` | Sobe do trecho para a rodovia: perfil por km, indicadores e matriz de horário | [corridors.py](src/risco_rodovias/corridors.py) |
| `map` | Empacota as tabelas de corredor em um HTML único | [risk_map.py](src/risco_rodovias/risk_map.py) |
| `verify` | Confere a previsão arquivada com o que aconteceu (fora do `run`) | [prospective.py](src/risco_rodovias/prospective.py) |
| `tune`, `report` | Busca de hiperparâmetros e resumo versionável dos resultados (fora do `run`) | [training.py](src/risco_rodovias/training.py), [summary.py](src/risco_rodovias/summary.py) |

Tudo roda em Spark local com tabelas Delta. O volume bruto é pequeno (cerca de 700 mil acidentes), mas a grade de previsão não é: 52 mil trechos × dias × 4 janelas dão 563 milhões de células entre 2018 e 2026.

### Coleta automática

O workflow [coletar.yml](.github/workflows/coletar.yml) roda toda segunda-feira às 6h17 de Brasília, sem depender da máquina de ninguém. A PRF atualiza uma vez por mês, sem dia certo; a checagem semanal limita o atraso a uma semana.

1. **Acha os links** na [página da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf), inclusive o de um ano novo.
2. **Baixa todos os anos e compara o hash** com o da última coleta. Se nada mudou, para aqui.
3. **Passa os dados pelas regras de qualidade** do silver. Lote reprovado não é guardado.
4. **Guarda o zip novo** no release `dados-prf`, com o começo do hash no nome, e registra a versão atual de cada ano em `manifesto.json`, no branch `dados`. A PRF substitui o arquivo no lugar, então esse histórico não existe na fonte.

Se algo falhar, o workflow abre uma issue, ou comenta na que já estiver aberta. Um ano que não baixa não impede os outros.

**A página é lida com desconfiança.** Várias linhas da tabela têm um segundo link, sem texto, que aponta para o arquivo de outro ano; só conta o link visível. Se faltar um ano, se dois anos apontarem para o mesmo arquivo ou se a página não abrir, nenhum link dela é usado: valem os da última coleta ou os de [prf_sources.yml](src/risco_rodovias/conf/prf_sources.yml), com um aviso. O `risco ingest` local usa a mesma leitura.

**A rotina para na qualidade dos dados, de propósito.** `verify` precisa da previsão arquivada e `score`, dos modelos treinados, e os dois ficam em `data/`, fora do repositório. Treinar de novo no executor criaria outro modelo a cada rodada, em vez de conferir o que foi publicado. Esses passos continuam manuais, com o comando de [Novembro de 2026, conferido](#novembro-de-2026-conferido).

O GitHub desliga workflows agendados de repositórios públicos após 60 dias sem atividade no repositório; se isso acontecer, é preciso religar na aba Actions.

## Decisões de projeto

**O trecho é `UF-BR-km`.** A PRF registra a rodovia e o quilômetro de cada acidente, então o trecho sai direto do boletim, sem cruzar coordenada com malha viária. A UF entra na chave porque a quilometragem reinicia em cada divisa.

**O alvo principal é acidente com vítima.** Em abril de 2018 o registro de acidentes sem vítima cai para menos da metade de um mês para o outro. É mudança de procedimento, não de realidade. Acidentes com vítima são estáveis ao longo de todo o período.

**O segundo alvo é acidente grave ou fatal, não só fatal.** São cerca de 20 mil células por ano com acidente grave ou fatal, contra 5 mil acidentes fatais: só os fatais dariam um rótulo raro demais para avaliar por ano. A gravidade entra no modelo apenas como histórico do trecho. A gravidade do acidente da própria célula é a resposta, e fica de fora pelo mesmo motivo que o clima.

**Nada do futuro entra nas features.** O retrato de um trecho no mês M só conta acidentes anteriores a M. Um trecho só passa a existir para o modelo no mês seguinte ao seu primeiro acidente; sem essa regra, a simples presença de um trecho na tabela já diria ao modelo que ali vai haver acidente. O custo é explícito: 2% dos acidentes de 2025 aconteceram em trechos sem nenhum registro anterior e estão fora do alcance do modelo. A coordenada do trecho, que é a mediana de todos os boletins dele, inclusive os futuros, não é feature nem coluna da tabela de modelagem; o mapa usa a coordenada calculada só com os boletins anteriores ao mês de referência.

**Clima, fase do dia e causa ficam de fora.** Essas colunas vêm do boletim, ou seja, só existem para células que tiveram acidente. Usá-las como feature seria entregar a resposta.

**Feature que não melhora a avaliação não entra.** Vale para o perfil por tipo de acidente. A taxa de todo o período entrou porque reduz a superestimação nos três anos de avaliação, sem mudar o ranqueamento.

**Negativos amostrados, com peso.** Menos de 0,1% das células tem acidente. A tabela de modelagem guarda todas as células com acidente e uma fração fixa das demais (1% no treino, 5% na avaliação), e cada linha carrega o número de células que representa. Todas as métricas usam esse peso, então as probabilidades e taxas saem na escala real. A amostra é decidida por hash da célula: reprocessar gera exatamente as mesmas linhas.

**Rodar de novo dá o mesmo resultado.** A amostra é decidida por hash, as linhas são ordenadas pela chave da célula antes do treino, o LightGBM roda em modo determinístico e o bootstrap tem semente fixa.

**O modelo é comparado com o que já se faz, e com algo mais simples que ele.** Os baselines são taxas históricas do trecho, com o pseudo-contador escolhido na validação em uma grade de 10 a 1 milhão. A regressão logística recebe as mesmas features. Um modelo que não supera "este trecho teve N acidentes nesta faixa de horário" não se justifica; um que mal supera uma regressão logística precisa dizer isso.

**O modelo que pontua não é o que foi avaliado.** As métricas são de um modelo treinado até 2023. Para prever o mês seguinte, o mesmo algoritmo é treinado de novo com todos os anos e o número de árvores escolhido na validação. O recalibrador é o do modelo de avaliação. Quem avalia esse modelo final é a conferência prospectiva.

**Carga incremental pelo que mudou.** A PRF republica o arquivo do ano corrente todo mês. O bronze recarrega só os anos cujo hash mudou. O gold compara uma impressão digital dos acidentes de cada mês com a da carga anterior e regrava só as partições a partir do primeiro mês diferente, porque o retrato do mês M só depende do que veio antes de M. O silver continua inteiro: a deduplicação é global e são 700 mil linhas. Um teste roda o incremental e a recarga total sobre os mesmos dados e exige o mesmo resultado. Na primeira republicação real, o arquivo de 2026 com novembro, o bronze recarregou só 2026 e o gold regravou 22 partições de 2026: 23 arquivos novos, contra 7.751 que já existiam, e nenhum de ano anterior.

**Lote ruim não substitui o bom.** As regras de qualidade (quarentena acima de 1% em um ano, mais de 2% sem coordenada, ano fechado com menos de 30 mil acidentes, id duplicado, data no futuro) são avaliadas antes da gravação do silver. Hoje o pior ano tem 0,31% em quarentena.

## Como rodar

O projeto roda inteiro em um notebook comum: Spark em modo local, tabelas Delta em disco e MLflow em um arquivo SQLite. Não depende de nuvem nem de conta em serviço nenhum.

Requisitos: [uv](https://docs.astral.sh/uv/), Java 8, 11 ou 17 (com `JAVA_HOME` apontando para ele, se a máquina tiver um Java mais novo como padrão). No macOS, o LightGBM também precisa de `brew install libomp`.

```bash
uv sync
uv run risco run
```

O comando roda as oito etapas em ordem: baixa ~35 MB de zips da PRF, monta as tabelas, treina os dois modelos, pontua o mês seguinte, calcula os corredores e gera `reports/mapa_corredores_AAAA-MM.html`. Com os arquivos já baixados, `uv run risco run --skip-ingest` dispensa a internet. `--fast` pula os diagnósticos do treino (ablações, regressão logística e intervalos) e grava os mesmos modelos; `--full` ignora o estado incremental e recarrega tudo.

Tempos medidos nesta revisão em um MacBook Air M3 de 16 GB, com o Spark limitado a 4 núcleos e 4 GB e **a máquina dividida com outros processos pesados**: bronze 1 min, silver 1 min, gold 4 min (recarga total), treino 23 min com todos os diagnósticos, pontuação 7 min, corredores 2 min e mapa 1 min, cerca de 40 minutos no total. Não é o tempo de uma máquina livre: antes desta revisão, sozinho, o pipeline inteiro levava de 7 a 8 minutos, dois terços deles no treino. O tempo com `--fast` em máquina livre não foi medido de novo.

Cada etapa também roda sozinha, o que ajuda a mostrar o pipeline por partes:

```bash
uv run risco ingest     # landing: zips da PRF, com manifesto e hash
uv run risco bronze     # linhas por ano (só os anos alterados)
uv run risco silver     # válidos x quarentena, e as regras de qualidade
uv run risco gold       # trechos, retratos mensais, células por período
uv run risco train      # tabela de métricas contra os baselines
uv run risco score      # previsão do mês seguinte, arquivada
uv run risco corridors  # indicadores por rodovia
uv run risco map        # mapa em HTML

uv run risco collect --state manifesto.json --out coleta  # o que a coleta agendada roda
uv run risco verify     # previsão arquivada x o que aconteceu
uv run risco tune       # busca de hiperparâmetros
uv run risco report     # docs/resultados: tabelas e gráficos do último treino
```

Tudo o que o pipeline gera fica em `data/` (fora do versionamento): `landing/` com os arquivos brutos, `lake/` com as tabelas Delta por camada e o estado da carga incremental, `models/` com os modelos e o `report.json`, e `mlflow/` com o histórico de rodadas. O que precisa ficar no repositório está em `docs/resultados/` e `reports/`.

O terminal mostra só o resultado de cada etapa. Os logs do Spark (inicialização, avisos) vão para `data/logs/spark.log`; com `RISCO_SPARK_LOGS=console` eles voltam ao terminal, o que ajuda a depurar. `RISCO_DRIVER_MEMORY` (padrão `6g`) e `SPARK_MASTER` (padrão `local[*,3]`) limitam memória e núcleos.

### Para apresentar

1. **O pipeline rodando:** `uv run risco run --skip-ingest --fast`. Cada etapa imprime o que produziu: linhas por ano, válidos e quarentena, células por período, e a tabela de métricas. Rodar de novo em seguida mostra o incremental: "nenhum arquivo novo", "nada a regravar".
2. **O mapa:** abra `reports/mapa_corredores_AAAA-MM.html` no navegador (precisa de internet para o mapa base; o ranking e os perfis funcionam sem ela). Ordene o ranking por "risco mais espalhado", abra a BR-251/MG, compare com a BR-381/MG e troque para "Perfil ao longo do km".
3. **As rodadas de treino:** `uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db`. Cada rodada traz parâmetros, a lista de features, as métricas de cada alternativa e os dois modelos.
4. **Os testes:** `uv run pytest`

### Testes, estilo e tipos

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

São 117 testes. Além das funções de cada camada, eles cobrem a leitura da página da PRF e a coleta agendada, a sessão Spark (a mesma do pipeline, com ANSI e Delta), a ida e volta nas tabelas, o registro no MLflow, a conferência prospectiva e um pipeline inteiro sobre dez anos de acidentes sintéticos, incluindo a carga incremental e um lote reprovado pelas regras de qualidade. O CI roda as quatro verificações.

## Do local para o Databricks

Esta versão é local de propósito: qualquer pessoa clona e roda. As escolhas técnicas, porém, foram as que levam direto a um lakehouse. Spark e Delta são os mesmos; as camadas bronze, silver e gold são as mesmas; pipeline e testes rodam com `spark.sql.ansi.enabled=true`, que é o padrão do Databricks. O que mudaria:

| Hoje, local | No Databricks |
|---|---|
| Arquivos brutos em `data/landing/` | Volume do Unity Catalog, lido com Auto Loader |
| Tabelas Delta por caminho em `data/lake/` | Tabelas gerenciadas no Unity Catalog, com linhagem e permissões |
| Estado incremental em arquivos JSON e `replaceWhere` | Change Data Feed do silver e `MERGE`, ou tabelas de streaming |
| Regras de qualidade e quarentena em código | Expectativas de um pipeline declarativo (Lakeflow) |
| `risco run` na linha de comando | Job mensal, acompanhando a atualização da PRF, com `verify` como primeira tarefa |
| MLflow em SQLite | MLflow gerenciado, modelo registrado no Unity Catalog |
| Tabela de modelagem levada ao pandas para treinar | O mesmo, em um nó maior; a pontuação já é distribuída (`mapInPandas`) |
| Mapa em arquivo HTML | Aplicação ou painel sobre `gold.corridors` |

Nada dessa coluna da direita foi implementado nem testado. É o desenho de para onde o projeto vai quando o volume justificar: com clima horário e malha viária completa, a grade passa da casa dos bilhões de células.

## Limitações

- **Sem exposição.** Não há dado aberto de volume de tráfego por trecho e horário. O modelo prevê onde e quando há mais acidentes, não onde é mais perigoso por veículo que passa. Um trecho movimentado e bem projetado pode aparecer acima de um trecho perigoso e vazio.
- **Risco baixo não é trecho seguro.** O modelo só conhece acidentes que a PRF registrou.
- **O "onde" domina o "quando".** A maior parte do poder de previsão vem do histórico do trecho, e o histórico simples já entrega a maior parte dele.
- **Uma conferência prospectiva só.** Novembro de 2026 confirmou o resultado de 2025, mas é um mês, e a previsão foi gerada depois dele (sem os dados dele).
- **Modelo e mapa ainda são os de outubro.** As tabelas bronze, silver e gold já têm novembro, carregado de forma incremental para a conferência. O modelo não foi retreinado e a previsão de dezembro não foi gerada, de propósito: retreinar logo depois de ver o mês conferido misturaria as duas coisas.
- **Sem clima.** A chuva é provavelmente o fator dinâmico mais importante e não está no modelo, porque exige uma fonte que exista para todas as células (ver próximos passos).
- **Janelas de 6 horas e meses fechados.** A previsão não reage a nada que aconteça dentro do mês.
- **Traçado aproximado no mapa**, derivado dos próprios acidentes.
- **Não há evidência de que alertar motoristas reduza acidentes.** O uso mais defensável é apoio a quem aloca recursos e a quem planeja uma viagem, não aviso durante a condução.

## Próximos passos

1. **Publicar a previsão antes do mês e conferir todo mês**, para a validação prospectiva valer também no calendário e acumular mais de um mês.
2. **Malha do DNIT (SNV)**, para o mapa ter o traçado real, para o universo de trechos deixar de depender de já ter havido acidente e para ter atributos físicos da via.
3. **Clima do INMET** por estação mais próxima e hora, como feature para todas as células. Para previsão, exige também previsão do tempo.
4. **Versão Databricks**, conforme a tabela acima, empacotada como Asset Bundle.
5. **Rede neural de grafos espaço-temporal em PyTorch**, tratando a rodovia como grafo, comparada contra este modelo com as mesmas métricas. É um experimento: em dados tabulares como estes, o esperado é empate ou ganho pequeno.

## Dados

Acidentes: [Dados Abertos da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf), arquivos "agrupados por ocorrência", 2017 em diante (quando os boletins passam a ter latitude e longitude). A fonte é atualizada mensalmente. Os links são lidos da página a cada ingestão; os de [prf_sources.yml](src/risco_rodovias/conf/prf_sources.yml) são a reserva.

Mapa base: [OpenFreeMap](https://openfreemap.org/), dados © OpenStreetMap.

## Licença

Código sob licença MIT.
