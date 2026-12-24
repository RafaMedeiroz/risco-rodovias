# risco-rodovias

Risco de acidentes nas rodovias federais brasileiras, por trecho de 1 km e faixa de horário, a partir dos dados abertos da Polícia Rodoviária Federal. São duas previsões: acidente com vítima e acidente grave ou fatal.

O projeto é um pipeline de dados completo, da ingestão ao modelo: baixa os boletins de acidente da PRF, trata e valida, monta a tabela de modelagem sem vazamento de informação do futuro, treina os modelos, compara com o que se faria sem modelo e publica a previsão do mês seguinte em um mapa.

## O problema

As rodovias federais registraram 72 mil acidentes e 6 mil mortes em 2025. Quem decide onde pôr viatura, ambulância ou sinalização costuma trabalhar com mapas de "pontos críticos": os trechos que mais tiveram acidente no passado. Esse mapa é estático. Ele não diferencia a terça de manhã do sábado à noite, nem um trecho que piorou nos últimos meses de um que melhorou.

Este projeto responde a uma pergunta mais específica: **neste trecho, nesta janela de 6 horas deste dia, qual a chance de haver acidente com vítima?** E a uma segunda, porque um acidente com ferido leve e um com morte não pesam igual: **qual a chance de haver acidente grave ou fatal?**

## Resultado

### Acidente com vítima

Avaliação em 2025, ano que o modelo nunca viu (treino até 2023, validação em 2024). A unidade é a célula `(trecho, data, janela de 6h)`: são 74 milhões de células no ano e 0,08% delas tem acidente com vítima.

| | Precisão média | Captura no top 1% | Top 5% | Top 10% | Calibração |
|---|---|---|---|---|---|
| Histórico do trecho, 12 meses | 0,0075 | 17,8% | 41,4% | 54,1% | 1,03 |
| Histórico do trecho na janela, 12 meses | 0,0068 | 18,0% | 38,5% | 47,3% | 1,05 |
| Histórico do trecho na janela, 36 meses | 0,0084 | 19,4% | 42,6% | 54,1% | 1,00 |
| Modelo sem horário nem calendário | 0,0083 | 18,1% | 43,2% | 57,0% | 1,11 |
| **Modelo** | **0,0102** | **20,3%** | **45,7%** | **59,2%** | 1,08 |

Como ler:

- **Captura no topo** é a métrica operacional. Ordenando todas as células do ano pelo risco previsto, que fração dos acidentes cai nas 1%, 5% ou 10% mais arriscadas.
- **Precisão média** resume o ranqueamento inteiro. Um sorteio valeria 0,0008.
- **Calibração** é acidentes previstos dividido por acidentes ocorridos; 1,00 é o ideal.

O que os números dizem:

- **O modelo supera o melhor baseline em todo o ranqueamento, e de forma estável.** Nos 10% de células mais arriscadas ele concentra 59,2% dos acidentes, contra 54,1% do melhor histórico. Em 2025 isso equivale a cerca de 3 mil acidentes com vítima a mais dentro da mesma área de cobertura. A precisão média é 21% maior. Em 2024 e em 2026 (janeiro a outubro) os números se repetem: 59,1% e 59,2%.
- **O ganho é real, mas modesto.** O histórico simples já leva a 54%. O modelo acrescenta 5 pontos percentuais no top 10% e 1 ponto no top 1%.
- **A maior parte do ganho vem de saber *quando*.** O mesmo modelo sem horário nem calendário fica no nível do baseline em precisão média (0,0083 contra 0,0084). O que ele acrescenta no top 10% vem de olhar os quilômetros vizinhos.
- **O calendário quase não contribui.** Histórico de 36 meses do trecho, histórico na mesma janela e vizinhança de 5 km respondem por 78% do ganho das árvores; a janela do dia, por 4%; o dia da semana, por 1%; feriados e feriadões, por menos de 0,2% somados.
- **O modelo superestima em 8%.** A taxa de acidentes por célula cai ao longo dos anos, porque o universo de trechos conhecidos cresce, e um modelo treinado até 2023 carrega a taxa antiga. O melhor baseline é mais bem calibrado. O retreino final com todos os dados deve reduzir isso, mas não há como medir sem esperar o futuro.

### Acidente grave ou fatal

Acidente grave ou fatal é o que deixa pelo menos um ferido grave ou um morto: 27% dos acidentes registrados no período. O evento é três vezes mais raro que o anterior (0,027% das células de 2025), e o modelo é outro, treinado nas mesmas células com esse rótulo.

| | Precisão média | Captura no top 1% | Top 5% | Top 10% | Calibração |
|---|---|---|---|---|---|
| Histórico de acidentes graves do trecho, 36 meses | 0,0016 | 13,7% | 33,3% | 44,9% | 1,02 |
| Histórico de acidentes graves do trecho na janela, 36 meses | 0,0013 | 12,7% | 29,3% | 37,4% | 1,02 |
| Histórico de acidentes com vítima na janela, 36 meses, convertido | 0,0017 | 14,3% | 34,0% | 45,3% | 1,01 |
| Modelo de acidente com vítima, convertido | 0,0021 | 14,8% | 36,7% | 50,2% | 1,07 |
| **Modelo de acidente grave** | **0,0022** | **15,4%** | **37,3%** | **51,3%** | 1,04 |

"Convertido" quer dizer multiplicado pela fração média de acidentes com vítima que são graves: é o que se obtém sem modelar gravidade nenhuma. Um sorteio valeria 0,0003 de precisão média.

O que os números dizem:

- **O modelo supera o histórico com folga.** Nos 10% de células mais arriscadas ficam 51,3% dos acidentes graves, contra 45,3% do melhor histórico, e a precisão média é 32% maior.
- **Quase todo esse ganho é saber onde e quando há acidente, não saber onde ele é mais grave.** O modelo de acidente com vítima, sem nenhuma informação nova, já chega a 50,2%. O modelo dedicado acrescenta 1 ponto percentual no top 10% e 7% de precisão média. É pouco, mas se repete em 2024 (50,6% contra 49,6%) e em 2026 (50,4% contra 49,4%).
- **Contar só os acidentes graves do trecho é pior do que contar todos.** Acidente grave é raro demais em 1 km para o histórico dele sozinho dizer muito; o sinal mais frequente prevê melhor o evento mais raro. As features de gravidade somam 7% do ganho das árvores, a maior parte vinda dos acidentes graves nos 5 km vizinhos.
- **Gravidade é mais difícil de prever que ocorrência.** O top 10% concentra 51% dos acidentes graves e 59% dos acidentes com vítima.
- **O perfil do trecho por tipo de acidente foi testado e não ajudou.** Colisão frontal e atropelamento são os tipos mais letais: dois em cada três com vítima são graves ou fatais, contra 28% nos demais tipos. Parecia o caminho para o modelo aprender gravidade. Com o histórico de colisões frontais, atropelamentos e saídas de pista do trecho e dos vizinhos como features, o top 10% foi de 51,3% para 51,2% e a precisão média de 0,00224 para 0,00222, com o mesmo empate em 2024 e 2026. As colunas ficaram fora do modelo e continuam no retrato mensal, para o mapa e para quem quiser repetir o teste. A hipótese mais provável é que o que decide a gravidade (velocidade, tipo de veículo, uso de cinto) acontece no acidente e não deixa rastro por quilômetro.

Relatório completo de cada rodada em `data/models/report.json` e no MLflow.

## Como funciona

```mermaid
flowchart LR
    PRF[(PRF<br/>dados abertos)] -->|ingest| L[landing<br/>CSV + manifesto]
    L -->|bronze| B[accidents_raw<br/>texto, contrato de colunas]
    B -->|silver| S[accidents<br/>tipado, validado, sem duplicata]
    B -.-> Q[accidents_quarantine<br/>com motivo]
    S -->|gold| SEG[segments]
    S -->|gold| F[segment_month_features<br/>histórico até o mês anterior]
    F --> C[cells<br/>positivos + amostra de negativos]
    C -->|train| M[2 modelos + relatório]
    F -->|score| R[risk_scores<br/>mês seguinte]
    M --> R
    R -->|map| H[mapa HTML]
```

| Etapa | O que faz | Código |
|---|---|---|
| `ingest` | Baixa o arquivo anual, detecta republicação pelo hash, recusa resposta que não seja zip | [ingest.py](src/risco_rodovias/ingest.py) |
| `bronze` | Alinha codificação, separador e nomes de coluna a um contrato; nada é convertido ou descartado | [bronze.py](src/risco_rodovias/bronze.py) |
| `silver` | Tipa, valida, remove duplicatas, cria a chave do trecho; o que falha vai para quarentena com o motivo | [silver.py](src/risco_rodovias/silver.py) |
| `gold` | Dimensão de trechos, retrato mensal do histórico, calendário e tabela de modelagem | [gold.py](src/risco_rodovias/gold.py) |
| `train` | Para cada alvo: baselines, LightGBM, avaliação temporal, retreino final, registro no MLflow | [model.py](src/risco_rodovias/model.py), [training.py](src/risco_rodovias/training.py) |
| `score` | Pontua todas as células do mês seguinte ao fim dos dados, de forma distribuída | [training.py](src/risco_rodovias/training.py) |
| `map` | Gera o mapa interativo em um HTML único, com uma camada por alvo | [risk_map.py](src/risco_rodovias/risk_map.py) |

Tudo roda em Spark local com tabelas Delta. O volume bruto é pequeno (694 mil acidentes), mas a grade de previsão não é: 52 mil trechos × dias × 4 janelas dão 563 milhões de células entre 2018 e 2026.

## Decisões de projeto

**O trecho é `UF-BR-km`.** A PRF registra a rodovia e o quilômetro de cada acidente, então o trecho sai direto do boletim, sem cruzar coordenada com malha viária. A UF entra na chave porque a quilometragem reinicia em cada divisa. A coordenada do trecho, usada só no mapa, é a mediana dos acidentes: 6% dos boletins trazem um ponto a mais de 5 km dos demais do mesmo quilômetro.

**O alvo principal é acidente com vítima.** Em abril de 2018 o registro de acidentes sem vítima cai para menos da metade de um mês para o outro. É mudança de procedimento, não de realidade. Acidentes com vítima são estáveis ao longo de todo o período.

**O segundo alvo é acidente grave ou fatal, não só fatal.** São cerca de 20 mil células por ano com acidente grave ou fatal, contra 5 mil acidentes fatais: só os fatais dariam um rótulo raro demais para avaliar por ano. A gravidade entra no modelo apenas como histórico do trecho (acidentes graves, mortos e feridos graves em 36 meses, no trecho e nos vizinhos). A gravidade do acidente da própria célula é a resposta, e fica de fora pelo mesmo motivo que o clima.

**Feature que não melhora a avaliação não entra.** O perfil por tipo de acidente fazia sentido e não mudou as métricas em nenhum dos três anos de avaliação, então ficou fora dos modelos. O registro do teste está em `TYPE_PROFILE_FEATURES`, em [gold.py](src/risco_rodovias/gold.py).

**Nada do futuro entra nas features.** O retrato de um trecho no mês M só conta acidentes anteriores a M. Um trecho só passa a existir para o modelo no mês seguinte ao seu primeiro acidente; sem essa regra, a simples presença de um trecho na tabela já diria ao modelo que ali vai haver acidente. O custo é explícito: 2% dos acidentes de 2025 aconteceram em trechos sem nenhum registro anterior e estão fora do alcance do modelo.

**Clima, fase do dia e causa ficam de fora.** Essas colunas vêm do boletim, ou seja, só existem para células que tiveram acidente. Usá-las como feature seria entregar a resposta.

**Negativos amostrados, com peso.** Menos de 0,1% das células tem acidente. A tabela de modelagem guarda todas as células com acidente e uma fração fixa das demais (1% no treino, 5% na avaliação), e cada linha carrega o número de células que representa. Todas as métricas usam esse peso, então as probabilidades e taxas saem na escala real. A amostra é decidida por hash da célula: reprocessar gera exatamente as mesmas linhas.

**Rodar de novo dá o mesmo resultado.** A amostra é decidida por hash, as linhas são ordenadas pela chave da célula antes do treino e o LightGBM roda em modo determinístico. Duas execuções completas produzem métricas idênticas.

**O modelo é comparado com o que já se faz.** Os baselines são taxas históricas do trecho, com o mesmo cuidado de ajuste em validação que o modelo recebe. Um modelo que não supera "este trecho teve N acidentes nesta faixa de horário" não se justifica.

**O modelo que pontua não é o que foi avaliado.** As métricas são de um modelo treinado até 2023. Para prever o mês seguinte, o mesmo algoritmo é treinado de novo com todos os anos e o número de árvores escolhido na validação. Os anos de avaliação guardam 5 vezes mais células sem acidente que os de treino; no retreino eles entram na mesma taxa do treino, usando o mesmo hash da amostragem.

## Como rodar

O projeto roda inteiro em um notebook comum: Spark em modo local, tabelas Delta em disco e MLflow em um arquivo SQLite. Não depende de nuvem nem de conta em serviço nenhum.

Requisitos: [uv](https://docs.astral.sh/uv/), Java 8, 11 ou 17. No macOS, o LightGBM também precisa de `brew install libomp`.

```bash
uv sync
uv run risco run
```

O comando roda as sete etapas em ordem: baixa ~35 MB de zips da PRF, monta as tabelas, treina os dois modelos, pontua o mês seguinte e gera `reports/mapa_risco_AAAA-MM.html`. Com os arquivos já baixados, `uv run risco run --skip-ingest` dispensa a internet e leva de 7 a 8 minutos em um MacBook Air M3 com 16 GB, dois terços deles no treino.

Cada etapa também roda sozinha, o que ajuda a mostrar o pipeline por partes:

```bash
uv run risco ingest     # landing: zips da PRF, com manifesto e hash
uv run risco bronze     # linhas por ano
uv run risco silver     # válidos x quarentena
uv run risco gold       # trechos, retratos mensais, células por período
uv run risco train      # tabela de métricas contra os baselines
uv run risco score      # previsão do mês seguinte
uv run risco map        # mapa em HTML
```

Tudo o que o pipeline gera fica em `data/` (fora do versionamento): `landing/` com os arquivos brutos, `lake/` com as tabelas Delta por camada, `models/` com os modelos e o `report.json`, e `mlflow/` com o histórico de rodadas.

O terminal mostra só o resultado de cada etapa. Os logs do Spark (inicialização, avisos) vão para `data/logs/spark.log`; com `RISCO_SPARK_LOGS=console` eles voltam ao terminal, o que ajuda a depurar.

### Para apresentar

1. **O pipeline rodando:** `uv run risco run --skip-ingest`. Cada etapa imprime o que produziu: linhas por ano, válidos e quarentena, células por período, e a tabela de métricas.
2. **O mapa:** abra `reports/mapa_risco_AAAA-MM.html` no navegador (precisa de internet para o mapa base). Troque a gravidade, o tipo de dia e o horário, passe o mouse em um trecho para ver o histórico de mortos, feridos graves, colisões frontais e atropelamentos, e clique em um trecho da tabela.
3. **As rodadas de treino:** `uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db`
4. **Os testes:** `uv run pytest`

### Testes e estilo

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Do local para o Databricks

Esta versão é local de propósito: qualquer pessoa clona e roda. As escolhas técnicas, porém, foram as que levam direto a um lakehouse. Spark e Delta são os mesmos; as camadas bronze, silver e gold são as mesmas; os testes rodam com `spark.sql.ansi.enabled=true`, que é o padrão do Databricks. O que mudaria:

| Hoje, local | No Databricks |
|---|---|
| Arquivos brutos em `data/landing/` | Volume do Unity Catalog, lido com Auto Loader |
| Tabelas Delta por caminho em `data/lake/` | Tabelas gerenciadas no Unity Catalog, com linhagem e permissões |
| Regras de validação e quarentena em código | Expectativas de um pipeline declarativo (Lakeflow) |
| `risco run` na linha de comando | Job mensal, acompanhando a atualização da PRF |
| MLflow em SQLite | MLflow gerenciado, modelo registrado no Unity Catalog |
| Tabela de modelagem levada ao pandas para treinar | O mesmo, em um nó maior; a pontuação já é distribuída (`mapInPandas`) |
| Mapa em arquivo HTML | Aplicação ou painel sobre `gold.risk_scores` |

Nada dessa coluna da direita foi implementado nem testado. É o desenho de para onde o projeto vai quando o volume justificar: com clima horário e malha viária completa, a grade passa da casa dos bilhões de células.

## Limitações

- **Sem exposição.** Não há dado aberto de volume de tráfego por trecho e horário. O modelo prevê onde e quando há mais acidentes, não onde é mais perigoso por veículo que passa. Um trecho movimentado e bem projetado pode aparecer acima de um trecho perigoso e vazio.
- **Risco baixo não é trecho seguro.** O modelo só conhece acidentes que a PRF registrou.
- **O "onde" domina o "quando".** A maior parte do poder de previsão vem do histórico do trecho. O ganho por saber o horário e o calendário existe e é estável, mas é menor.
- **Sem clima.** A chuva é provavelmente o fator dinâmico mais importante e não está no modelo, porque exige uma fonte que exista para todas as células (ver próximos passos).
- **Janelas de 6 horas e meses fechados.** A previsão não reage a nada que aconteça dentro do mês.
- **Não há evidência de que alertar motoristas reduza acidentes.** O uso mais defensável é apoio a quem aloca recursos e a quem planeja uma viagem, não aviso durante a condução.

## Próximos passos

1. **Clima do INMET** por estação mais próxima e hora, como feature para todas as células. Para previsão, exige também previsão do tempo.
2. **Malha do DNIT (SNV)**, para o universo de trechos deixar de depender de já ter havido acidente e para ter atributos físicos da via.
3. **Versão Databricks**, conforme a tabela acima, empacotada como Asset Bundle.
4. **Rede neural de grafos espaço-temporal em PyTorch**, tratando a rodovia como grafo, comparada contra este modelo com as mesmas métricas. É um experimento: em dados tabulares como estes, o esperado é empate ou ganho pequeno.

## Dados

Acidentes: [Dados Abertos da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf), arquivos "agrupados por ocorrência", 2017 em diante (quando os boletins passam a ter latitude e longitude). A fonte é atualizada mensalmente. Os identificadores dos arquivos ficam em [prf_sources.yml](src/risco_rodovias/conf/prf_sources.yml) e precisam ser conferidos quando a PRF troca os links.

Mapa base: [OpenFreeMap](https://openfreemap.org/), dados © OpenStreetMap.

## Licença

Código sob licença MIT.
