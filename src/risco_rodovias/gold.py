"""Gold: as tabelas que o modelo consome.

A pergunta do modelo é: *neste trecho, nesta janela de 6 horas deste dia, vai
haver acidente com vítima?* A unidade de previsão é a **célula**
``(trecho, data, janela)``.

Tabelas:

``segments``                dimensão de trechos (descritiva: não alimenta o modelo).
``segment_month_features``  retrato do histórico de cada trecho no início de
                            cada mês.
``calendar``                o que se sabe de uma data com antecedência.
``cells``                   células rotuladas e amostradas, com as features.

Duas regras valem para tudo aqui e são o que torna a avaliação honesta:

1. **Nada do futuro.** O retrato do mês M só enxerga acidentes anteriores a M,
   e um trecho só entra no universo de M se já tinha acidente registrado antes
   de M. Sem isso o modelo "saberia" que um trecho novo vai ter acidente pelo
   simples fato de ele existir na tabela. Pelo mesmo motivo a coordenada do
   trecho não é feature: ela é a mediana de todos os boletins do trecho,
   inclusive os posteriores a M (ver ``SEGMENT_FEATURES``).
2. **Só o que é conhecido antes.** Clima, fase do dia e causa vêm do boletim do
   acidente: só existem para células que tiveram acidente. Usá-los como
   feature seria entregar a resposta ao modelo, então ficam de fora.

O alvo principal (``y``) é acidente **com vítima**. Em abril de 2018 o registro
de acidentes sem vítima cai para menos da metade (mudança de procedimento, não
de realidade), então contar todos os acidentes misturaria dois regimes.

O segundo alvo (``y_severe``) é acidente **grave ou fatal**: pelo menos um
ferido grave ou um morto. Ele usa as mesmas células. Como todo acidente grave é
um acidente com vítima, todas as células positivas dele já estão na tabela, e
as demais entram como negativas com o peso que já tinham.

A gravidade entra no modelo só como **histórico** do trecho. A gravidade do
acidente da própria célula é a resposta, não uma pista. O mesmo vale para o
tipo de acidente (``ACCIDENT_TYPES``): o retrato guarda o perfil do que já
aconteceu no trecho, que o mapa mostra. Esse perfil foi testado como feature e
não melhorou nenhum dos dois modelos (ver ``TYPE_PROFILE_FEATURES``).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from risco_rodovias.spark import one_row

WINDOW_HOURS = 6
N_WINDOWS = 24 // WINDOW_HOURS
# Meses de histórico exigidos antes do primeiro retrato.
BURN_IN_MONTHS = 12
SAMPLE_BUCKETS = 1000

# Feriados facultativos que mexem com o movimento nas estradas. Os demais
# (ex.: Dia do Servidor Público) não geram viagem.
_TRAVEL_OPTIONAL_HOLIDAYS = (
    "Carnaval",
    "Corpus Christi",
    "Véspera de Natal",
    "Véspera de Ano-Novo",
)

# Tipos de acidente que entram no perfil do trecho, como a PRF os escreve (em
# minúsculas). Colisão frontal e atropelamento são os dois tipos em que mais de
# 60% dos acidentes com vítima são graves ou fatais; nos demais a fração fica
# entre 16% e 44%. Saída de pista é o tipo ligado ao traçado da via. Os três
# têm o mesmo nome de 2017 a 2026; as colisões laterais ficam de fora porque
# foram reclassificadas entre 2018 e 2021.
ACCIDENT_TYPES = {
    "frontal": "colisão frontal",
    "pedestrian": "atropelamento de pedestre",
    "run_off": "saída de leito carroçável",
}

HISTORY_FEATURES = (
    "hist_victims_3m",
    "hist_victims_12m",
    "hist_victims_36m",
    "hist_severe_12m",
    "hist_severe_36m",
    "hist_fatal_36m",
    "hist_deaths_36m",
    "hist_serious_injuries_36m",
    "hist_weekend_12m",
    "hist_same_window_12m",
    "hist_same_window_36m",
    "hist_severe_same_window_36m",
    "months_since_last",
    "history_months",
    "hist_victims_all_rate",
    "nbr2_victims_12m",
    "nbr5_victims_12m",
    "nbr5_severe_36m",
    "road_victims_12m",
    "share_severe",
    "share_urban",
    "share_single_lane",
    "share_curve",
)
# Perfil do trecho por tipo de acidente. Está no retrato mensal, mas **fora do
# modelo**: somadas às features acima, estas colunas não mudaram a captura nem
# a precisão média de nenhum dos dois alvos em 2024, 2025 e 2026 (diferenças
# de 0,1 ponto percentual, para cima e para baixo). Para repetir o teste,
# basta somá-las a HISTORY_FEATURES e rodar ``risco train``: elas já estão em
# ``cells``.
#
# Essa decisão olhou as métricas de 2025 e de 2026. Por isso esses dois anos
# não são mais "dados que o modelo nunca viu" no sentido estrito: nenhuma
# linha deles entrou no treino, mas eles já serviram para escolher features.
# O teste limpo é o prospectivo (``prospective.py``).
TYPE_PROFILE_FEATURES = (
    "hist_frontal_36m",
    "hist_pedestrian_36m",
    "nbr5_frontal_36m",
    "nbr5_pedestrian_36m",
    "share_frontal",
    "share_pedestrian",
    "share_run_off",
)
CALENDAR_FEATURES = (
    "dow",
    "month",
    "is_weekend",
    "is_holiday",
    "is_long_weekend",
    "is_long_weekend_eve",
)
# Latitude e longitude ficaram fora: a coordenada do trecho é a mediana de
# todos os boletins, inclusive futuros, e tirá-la não muda o resultado (top
# 10% de 59,2% para 59,1% em 2025; precisão média igual). A posição ao longo
# da rodovia já está em ``uf``, ``br`` e ``km_segment``.
SEGMENT_FEATURES = ("uf", "br", "km_segment")
FEATURES = ("window", *CALENDAR_FEATURES, *HISTORY_FEATURES, *SEGMENT_FEATURES)
CATEGORICAL_FEATURES = ("uf",)


@dataclass(frozen=True)
class SplitConfig:
    """Divisão temporal: o modelo treina no passado e é avaliado no futuro."""

    valid_start: dt.date = dt.date(2024, 1, 1)
    test_start: dt.date = dt.date(2025, 1, 1)
    holdout_start: dt.date = dt.date(2026, 1, 1)
    # Fração das células sem acidente que é mantida, em milésimos. Todas as
    # células com acidente ficam. Avaliação guarda mais negativos que o treino
    # para as métricas terem menos ruído.
    train_keep_permille: int = 10
    eval_keep_permille: int = 50


def _month_idx(date_col: str) -> Column:
    return F.year(date_col) * 12 + F.month(date_col) - 1


def _month_start(idx_col: str) -> Column:
    idx = F.col(idx_col)
    return F.make_date(F.floor(idx / 12).cast("int"), (idx % 12 + 1).cast("int"), F.lit(1))


def label_accidents(accidents: DataFrame) -> DataFrame:
    return (
        accidents.withColumn("window", F.floor(F.col("occurred_hour") / WINDOW_HOURS).cast("int"))
        .withColumn("month_idx", _month_idx("occurred_date"))
        .withColumn("has_victims", F.col("severity") != "sem_vitima")
        .withColumn("is_severe", F.col("severity").isin("grave", "fatal"))
        .withColumn("is_fatal", F.col("severity") == "fatal")
    )


def build_segments(accidents: DataFrame) -> DataFrame:
    """Um trecho por linha, com tudo o que já se registrou nele.

    É uma dimensão descritiva, de todo o período: **não** entra no modelo nem
    na tabela de modelagem, porque enxerga o futuro de qualquer mês de
    referência. A coordenada é a **mediana** dos acidentes do trecho: cerca de
    6% dos boletins trazem um ponto a mais de 5 km dos demais do mesmo km, e a
    média seria arrastada por eles.
    """
    acc = label_accidents(accidents)
    return acc.groupBy("segment_id", "uf", "br", "km_segment").agg(
        F.expr("percentile_approx(latitude, 0.5)").alias("latitude"),
        F.expr("percentile_approx(longitude, 0.5)").alias("longitude"),
        F.count("latitude").alias("n_coords"),
        F.min("occurred_date").alias("first_accident_date"),
        F.max("occurred_date").alias("last_accident_date"),
        F.count("*").alias("n_accidents"),
        F.sum(F.col("has_victims").cast("int")).alias("n_victim_accidents"),
        F.sum("mortos").alias("n_deaths"),
        F.mode("municipio").alias("municipio"),
    )


def build_segment_month_features(accidents: DataFrame) -> DataFrame:
    """Retrato do histórico de cada trecho em ``ref_month`` (primeiro dia do mês).

    Tudo aqui é contagem de acidentes com vítima **antes** de ``ref_month``,
    no total e por gravidade. O último retrato é o do mês seguinte ao fim dos
    dados: é ele que alimenta a previsão para frente.
    """
    acc = label_accidents(accidents)
    start_idx, end_idx = one_row(acc.agg(F.min("month_idx"), F.max("month_idx")))
    first_ref_idx, last_ref_idx = start_idx + BURN_IN_MONTHS, end_idx + 1

    def count_if(cond: Column) -> Column:
        return F.sum(cond.cast("int"))

    count_cols = {
        "n_victims": F.count("*"),
        "n_severe": count_if(F.col("is_severe")),
        "n_fatal": count_if(F.col("is_fatal")),
        "n_deaths": F.sum("mortos"),
        "n_serious_injuries": F.sum("feridos_graves"),
        **{
            f"n_{name}": count_if(F.coalesce(F.lower("tipo_acidente") == label, F.lit(False)))
            for name, label in ACCIDENT_TYPES.items()
        },
        **{f"n_w{w}": count_if(F.col("window") == w) for w in range(N_WINDOWS)},
        **{
            f"n_severe_w{w}": count_if(F.col("is_severe") & (F.col("window") == w))
            for w in range(N_WINDOWS)
        },
        "n_weekend": count_if(F.dayofweek("occurred_date").isin(1, 7)),
        "n_urban": count_if(F.col("is_urban")),
        "n_single_lane": count_if(F.col("tipo_pista") == "Simples"),
        "n_curve": count_if(F.col("tracado_via").contains("Curva")),
    }
    monthly = (
        acc.where("has_victims")
        .groupBy("segment_id", "month_idx")
        .agg(*[expr.alias(name) for name, expr in count_cols.items()])
    )

    # Uma linha por trecho e mês, do primeiro acidente do trecho em diante,
    # para que os meses sem acidente contem como zero nas janelas móveis.
    spine = (
        acc.groupBy("segment_id", "uf", "br", "km_segment")
        .agg(F.min("month_idx").alias("first_idx"))
        .withColumn("month_idx", F.explode(F.sequence(F.col("first_idx"), F.lit(last_ref_idx))))
    )
    dense = spine.join(monthly, ["segment_id", "month_idx"], "left").fillna(
        0, subset=list(count_cols)
    )

    by_segment = Window.partitionBy("segment_id").orderBy("month_idx")

    def trailing(col: str, months: int) -> Column:
        return F.coalesce(F.sum(col).over(by_segment.rangeBetween(-months, -1)), F.lit(0))

    def prior(col: str) -> Column:
        window = by_segment.rangeBetween(Window.unboundedPreceding, -1)
        return F.coalesce(F.sum(col).over(window), F.lit(0))

    last_victim_idx = F.max(F.when(F.col("n_victims") > 0, F.col("month_idx"))).over(
        by_segment.rangeBetween(Window.unboundedPreceding, -1)
    )
    history = dense.select(
        "segment_id",
        "uf",
        "br",
        "km_segment",
        "month_idx",
        "first_idx",
        trailing("n_victims", 3).alias("hist_victims_3m"),
        trailing("n_victims", 12).alias("hist_victims_12m"),
        trailing("n_victims", 36).alias("hist_victims_36m"),
        trailing("n_severe", 12).alias("hist_severe_12m"),
        trailing("n_severe", 36).alias("hist_severe_36m"),
        trailing("n_fatal", 36).alias("hist_fatal_36m"),
        trailing("n_deaths", 36).alias("hist_deaths_36m"),
        trailing("n_serious_injuries", 36).alias("hist_serious_injuries_36m"),
        trailing("n_frontal", 36).alias("hist_frontal_36m"),
        trailing("n_pedestrian", 36).alias("hist_pedestrian_36m"),
        trailing("n_weekend", 12).alias("hist_weekend_12m"),
        *[trailing(f"n_w{w}", 12).alias(f"hist_w{w}_12m") for w in range(N_WINDOWS)],
        *[trailing(f"n_w{w}", 36).alias(f"hist_w{w}_36m") for w in range(N_WINDOWS)],
        *[trailing(f"n_severe_w{w}", 36).alias(f"hist_severe_w{w}_36m") for w in range(N_WINDOWS)],
        (F.col("month_idx") - last_victim_idx).alias("months_since_last"),
        # Quanto histórico existe: as janelas de 36 meses dos primeiros anos
        # enxergam menos que 36 meses, e o modelo precisa saber disso.
        (F.col("month_idx") - F.lit(start_idx)).alias("history_months"),
        prior("n_victims").alias("_prior_victims"),
        prior("n_severe").alias("_prior_severe"),
        *[prior(f"n_{name}").alias(f"_prior_{name}") for name in ACCIDENT_TYPES],
        prior("n_urban").alias("_prior_urban"),
        prior("n_single_lane").alias("_prior_single_lane"),
        prior("n_curve").alias("_prior_curve"),
    ).where((F.col("month_idx") > F.col("first_idx")) & (F.col("month_idx") >= first_ref_idx))

    def share(col: str) -> Column:
        return F.when(F.col("_prior_victims") > 0, F.col(col) / F.col("_prior_victims"))

    # Vizinhança ao longo da mesma rodovia: km é a distância que importa.
    along_road = Window.partitionBy("uf", "br", "month_idx").orderBy("km_segment")
    whole_road = Window.partitionBy("uf", "br", "month_idx")

    def neighbours(col: str, radius_km: int) -> Column:
        total = F.sum(col).over(along_road.rangeBetween(-radius_km, radius_km))
        return total - F.col(col)

    return history.select(
        "segment_id",
        _month_start("month_idx").alias("ref_month"),
        "uf",
        "br",
        "km_segment",
        "hist_victims_3m",
        "hist_victims_12m",
        "hist_victims_36m",
        "hist_severe_12m",
        "hist_severe_36m",
        "hist_fatal_36m",
        "hist_deaths_36m",
        "hist_serious_injuries_36m",
        "hist_frontal_36m",
        "hist_pedestrian_36m",
        "hist_weekend_12m",
        *[f"hist_w{w}_12m" for w in range(N_WINDOWS)],
        *[f"hist_w{w}_36m" for w in range(N_WINDOWS)],
        *[f"hist_severe_w{w}_36m" for w in range(N_WINDOWS)],
        "months_since_last",
        "history_months",
        # Acidentes com vítima por mês desde o início dos dados. As janelas de
        # 12 e 36 meses não distinguem "um acidente em 2 anos de registro" de
        # "um acidente em 9 anos"; esta taxa distingue, e tem o mesmo sentido
        # em qualquer ano, ao contrário de ``history_months``, que só cresce.
        (F.col("_prior_victims") / F.col("history_months")).alias("hist_victims_all_rate"),
        neighbours("hist_victims_12m", 2).alias("nbr2_victims_12m"),
        neighbours("hist_victims_12m", 5).alias("nbr5_victims_12m"),
        # Acidente grave é raro demais para 1 km sozinho dizer muito: os
        # vizinhos e uma janela mais longa dão volume ao sinal.
        neighbours("hist_severe_36m", 5).alias("nbr5_severe_36m"),
        neighbours("hist_frontal_36m", 5).alias("nbr5_frontal_36m"),
        neighbours("hist_pedestrian_36m", 5).alias("nbr5_pedestrian_36m"),
        F.sum("hist_victims_12m").over(whole_road).alias("road_victims_12m"),
        # De cada acidente com vítima do trecho, quantos foram graves ou fatais.
        share("_prior_severe").alias("share_severe"),
        # Perfil do trecho: de cada acidente com vítima, quantos de cada tipo.
        *[share(f"_prior_{name}").alias(f"share_{name}") for name in ACCIDENT_TYPES],
        share("_prior_urban").alias("share_urban"),
        share("_prior_single_lane").alias("share_single_lane"),
        share("_prior_curve").alias("share_curve"),
    )


def calendar_frame(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Calendário em pandas (é pequeno): fins de semana, feriados e feriadões.

    Feriadão é uma sequência de 3 ou mais dias de folga seguidos que contém um
    feriado, contando a "ponte" de segunda ou sexta quando o feriado cai na
    terça ou na quinta.
    """
    import holidays

    years = range(start.year - 1, end.year + 2)
    public = holidays.country_holidays("BR", years=years, categories=("public",))
    optional = holidays.country_holidays("BR", years=years, categories=("optional",))
    holiday_dates = set(public) | {
        day for day, name in optional.items() if name in _TRAVEL_OPTIONAL_HOLIDAYS
    }

    one_day = dt.timedelta(days=1)
    days_off = set(holiday_dates)
    for day in holiday_dates:
        if day.weekday() == 1:  # terça: emenda a segunda
            days_off.add(day - one_day)
        elif day.weekday() == 3:  # quinta: emenda a sexta
            days_off.add(day + one_day)

    def is_off(day: dt.date) -> bool:
        return day.weekday() >= 5 or day in days_off

    long_weekend: set[dt.date] = set()
    eves: set[dt.date] = set()
    day = dt.date(start.year - 1, 1, 1)
    last = dt.date(end.year + 1, 12, 31)
    while day <= last:
        if not is_off(day):
            day += one_day
            continue
        run = [day]
        while is_off(run[-1] + one_day):
            run.append(run[-1] + one_day)
        if len(run) >= 3 and any(d in holiday_dates for d in run):
            long_weekend.update(run)
            eves.add(run[0] - one_day)  # dia de saída para a estrada
        day = run[-1] + one_day

    dates = pd.date_range(start, end, freq="D").date
    return pd.DataFrame(
        {
            "date": dates,
            "dow": [d.isoweekday() for d in dates],  # 1 = segunda ... 7 = domingo
            "month": [d.month for d in dates],
            "is_weekend": [d.weekday() >= 5 for d in dates],
            "is_holiday": [d in holiday_dates for d in dates],
            "is_long_weekend": [d in long_weekend for d in dates],
            "is_long_weekend_eve": [d in eves for d in dates],
        }
    )


def build_calendar(spark: SparkSession, start: dt.date, end: dt.date) -> DataFrame:
    return spark.createDataFrame(calendar_frame(start, end))


def expand_cells(snapshot_keys: DataFrame) -> DataFrame:
    """``(segment_id, ref_month)`` -> todas as células do mês."""
    return snapshot_keys.withColumn(
        "date", F.explode(F.sequence(F.col("ref_month"), F.last_day("ref_month")))
    ).withColumn("window", F.explode(F.array(*[F.lit(w) for w in range(N_WINDOWS)])))


def attach_features(cells: DataFrame, features: DataFrame, calendar: DataFrame) -> DataFrame:
    """Junta a ``(segment_id, ref_month, date, window)`` as features do modelo."""

    # (prefixo das colunas por janela, período) -> feature "na mesma janela"
    same_window_features = {
        "hist_same_window_12m": ("hist_w", "12m"),
        "hist_same_window_36m": ("hist_w", "36m"),
        "hist_severe_same_window_36m": ("hist_severe_w", "36m"),
    }

    def same_window(prefix: str, suffix: str) -> Column:
        picked = F.when(F.col("window") == 0, F.col(f"{prefix}0_{suffix}"))
        for w in range(1, N_WINDOWS):
            picked = picked.when(F.col("window") == w, F.col(f"{prefix}{w}_{suffix}"))
        return picked

    joined = cells.join(features, ["segment_id", "ref_month"]).join(F.broadcast(calendar), "date")
    for name, (prefix, suffix) in same_window_features.items():
        joined = joined.withColumn(name, same_window(prefix, suffix))
    per_window = [
        f"{prefix}{w}_{suffix}"
        for prefix, suffix in same_window_features.values()
        for w in range(N_WINDOWS)
    ]
    return joined.drop(*per_window)


def build_cells(
    accidents: DataFrame,
    features: DataFrame,
    calendar: DataFrame,
    config: SplitConfig | None = None,
    since: dt.date | None = None,
) -> DataFrame:
    """Tabela de modelagem: todas as células com acidente mais uma amostra das demais.

    A grade completa tem centenas de milhões de células e menos de 0,1% delas
    tem acidente. Guardar todos os positivos e uma fração fixa dos negativos
    preserva a informação; ``weight`` devolve a cada linha o número de células
    que ela representa, para que taxas e probabilidades continuem na escala
    real.

    A amostra é decidida por hash da célula, não por sorteio: reprocessar dá
    exatamente as mesmas linhas. O hash fica na tabela (``sample_bucket``, de 0
    a 999): quem precisar de uma amostra menor filtra por ele e continua com
    um subconjunto exato da mesma amostra.

    ``since`` limita a saída aos meses a partir dele: é a carga incremental,
    que só regrava os meses cujos acidentes mudaram.
    """
    config = config or SplitConfig()
    acc = label_accidents(accidents).where("has_victims")
    last_data_month = one_row(acc.agg(F.max(F.trunc("occurred_date", "month"))))[0]

    positives = acc.groupBy("segment_id", F.col("occurred_date").alias("date"), "window").agg(
        F.count("*").alias("n_accidents"),
        F.max(F.col("is_severe").cast("int")).alias("y_severe"),
    )

    keep_permille = F.when(
        F.col("date") >= F.lit(config.valid_start), F.lit(config.eval_keep_permille)
    ).otherwise(F.lit(config.train_keep_permille))
    bucket = F.pmod(F.xxhash64("segment_id", "date", "window"), F.lit(SAMPLE_BUCKETS))

    # O retrato do mês seguinte ao fim dos dados não tem rótulo: fica fora.
    keys = features.where(F.col("ref_month") <= F.lit(last_data_month)).select(
        "segment_id", "ref_month"
    )
    if since is not None:
        keys = keys.where(F.col("ref_month") >= F.lit(since))
    cell = ["segment_id", "date", "window"]

    # Negativos: o filtro por hash roda antes de qualquer join, linha a linha,
    # então a grade completa nunca é embaralhada nem materializada.
    negatives = (
        expand_cells(keys)
        .where(bucket < keep_permille)
        .join(F.broadcast(positives.select(*cell)), cell, "left_anti")
        .select("segment_id", "ref_month", "date", "window")
    )
    # Positivos: só os de trechos que já estavam no universo naquele mês.
    in_universe = (
        positives.withColumn("ref_month", F.trunc("date", "month"))
        .join(keys, ["segment_id", "ref_month"])
        .select("segment_id", "ref_month", "date", "window", "n_accidents", "y_severe")
    )
    labelled = negatives.unionByName(in_universe, allowMissingColumns=True).withColumn(
        "y", F.col("n_accidents").isNotNull().cast("int")
    )
    sampled = labelled.select(
        "segment_id",
        "ref_month",
        "date",
        "window",
        "y",
        F.coalesce("y_severe", F.lit(0)).alias("y_severe"),
        F.coalesce("n_accidents", F.lit(0)).alias("n_accidents"),
        bucket.cast("int").alias("sample_bucket"),
        F.when(F.col("y") == 1, F.lit(1.0))
        .otherwise(F.lit(float(SAMPLE_BUCKETS)) / keep_permille)
        .alias("weight"),
        F.when(F.col("date") >= F.lit(config.holdout_start), "holdout")
        .when(F.col("date") >= F.lit(config.test_start), "test")
        .when(F.col("date") >= F.lit(config.valid_start), "valid")
        .otherwise("train")
        .alias("split"),
    )
    return attach_features(sampled, features, calendar)


def build_scoring_grid(features: DataFrame, calendar: DataFrame, ref_month: dt.date) -> DataFrame:
    """Grade completa de um mês, sem rótulo, para o modelo pontuar."""
    keys = features.where(F.col("ref_month") == F.lit(ref_month)).select("segment_id", "ref_month")
    return attach_features(expand_cells(keys), features, calendar)
