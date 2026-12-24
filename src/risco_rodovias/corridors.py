"""Gold: a rodovia como unidade de análise.

O modelo trabalha por trecho de 1 km, mas quem olha um mapa pensa em rodovia:
"a BR-251 é perigosa do começo ao fim". Este módulo sobe um nível e descreve o
**corredor**, que é a rodovia dentro de uma UF (``BR-251/MG``) ou a rodovia
inteira (``BR-251``).

Tabelas:

``corridor_km``           uma linha por quilômetro do corredor, inclusive os
                          que nunca tiveram acidente: traçado limpo, contagens
                          e a média móvel ao longo do km.
``corridors``             uma linha por corredor: taxas por 100 km, tendência,
                          previsão do mês seguinte e concentração.
``corridor_time_matrix``  dia da semana x janela de 6 h de cada corredor.

Três escolhas que valem para tudo aqui:

1. **Tudo é por quilômetro, não por veículo.** Não há dado aberto de volume de
   tráfego por trecho. Uma rodovia movimentada aparece acima de uma rodovia
   perigosa e vazia, e nenhuma coluna desta tabela corrige isso.
2. **É um retrato em ``ref_month``.** Só entram acidentes anteriores ao mês de
   referência, como nas features do modelo. A coordenada também.
3. **A extensão é a que a PRF registra.** O corredor vai do primeiro ao último
   quilômetro com acidente registrado; uma lacuna maior que ``MAX_GAP_KM`` sem
   nenhum registro é tratada como trecho que não existe (rodovia interrompida
   ou fora da jurisdição federal) e não conta na extensão.
"""

from __future__ import annotations

import datetime as dt
import zlib

import numpy as np
import pandas as pd
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from risco_rodovias.gold import label_accidents
from risco_rodovias.spark import one_row

# Lacuna, em km, a partir da qual o corredor é considerado interrompido.
MAX_GAP_KM = 20
# A média móvel de um km olha este raio para cada lado (11 km no total).
SMOOTH_RADIUS_KM = 5
# Tamanho do bloco usado para medir concentração. Em 1 km o acidente grave é
# raro demais: quase todo km tem zero ou um, e qualquer rodovia pareceria
# "concentrada" por puro acaso.
BLOCK_KM = 10
# Abaixo disto não se classifica o padrão do corredor.
MIN_EXTENT_KM = 50
MIN_SEVERE = 30
# Limiares do índice de concentração (0 = espalhado como o acaso; 1 = tudo em
# um bloco). São os terços da distribuição dos 173 corredores classificáveis
# em novembro de 2026 (0,31 e 0,44), arredondados: um terço dos corredores cai
# em cada padrão.
SPREAD_BELOW = 0.30
CONCENTRATED_ABOVE = 0.45
# Menos que isto, somando os dois períodos, não sustenta falar em tendência.
MIN_TREND_EVENTS = 20
_TREND_Z = 1.96

SEVERITIES = ("victims", "severe", "deaths")
# período -> (meses atrás, do mais recente ao mais antigo)
PERIODS = {"12m": (1, 12), "prev12m": (13, 24), "36m": (1, 36)}
COUNT_COLUMNS = tuple(f"{sev}_{period}" for period in PERIODS for sev in SEVERITIES)
EXPECTED_COLUMNS = ("expected_victims", "expected_severe")
# Colunas que ganham média móvel ao longo do km e viram camada do mapa.
VALUE_COLUMNS = (
    *(f"{sev}_{period}" for period in ("12m", "36m") for sev in SEVERITIES),
    *EXPECTED_COLUMNS,
)

# Um ponto a mais que isto da mediana dos vizinhos está fora do traçado.
_MEDIAN_WINDOW_KM = 10
_MAX_DEVIATION_KM = 8.0
# Dois pontos seguidos não podem estar mais longe, em linha reta, do que a
# distância pela rodovia (com folga para marco quilométrico impreciso).
_STRETCH = 1.3
_SLACK_KM = 3.0
# Acima desta folga o salto não é imprecisão: a quilometragem mudou de lugar
# (rodovia interrompida, trecho coincidente com outra BR) e a linha quebra.
_BREAK_SLACK_KM = 15.0
# A linha desenhada é a média de 5 km do traçado interpolado: a coordenada de
# um km oscila 1 ou 2 km em torno da pista e, sem isso, a linha ziguezagueia.
_TRACE_SMOOTH_KM = 2


def corridor_id(br: int, uf: str | None = None) -> str:
    return f"BR-{br:03d}/{uf}" if uf else f"BR-{br:03d}"


def build_km_history(accidents: DataFrame, ref_month: dt.date) -> DataFrame:
    """Histórico de cada quilômetro conhecido antes de ``ref_month``.

    As contagens são de acidentes **com vítima**, pelo mesmo motivo do modelo:
    o registro de acidente sem vítima mudou em 2018. ``deaths`` conta pessoas.
    """
    acc = label_accidents(accidents).where(F.col("occurred_date") < F.lit(ref_month))
    months_back = F.months_between(F.lit(ref_month), F.trunc("occurred_date", "month")).cast("int")

    def total(severity: str, period: str) -> Column:
        newest, oldest = PERIODS[period]
        inside = F.col("has_victims") & months_back.between(newest, oldest)
        value = {
            "victims": F.lit(1),
            "severe": F.col("is_severe").cast("int"),
            "deaths": F.col("mortos"),
        }[severity]
        return F.coalesce(F.sum(F.when(inside, value)), F.lit(0)).cast("int")

    return acc.groupBy("segment_id", "uf", "br", "km_segment").agg(
        F.expr("percentile_approx(latitude, 0.5)").alias("latitude"),
        F.expr("percentile_approx(longitude, 0.5)").alias("longitude"),
        F.mode("municipio").alias("municipio"),
        *[total(sev, period).alias(f"{sev}_{period}") for period in PERIODS for sev in SEVERITIES],
    )


def expected_by_segment(scores: DataFrame) -> DataFrame:
    """Soma das probabilidades do mês: quantas janelas com acidente se espera no trecho."""
    return scores.groupBy("segment_id").agg(
        F.sum("risk").alias("expected_victims"), F.sum("risk_severe").alias("expected_severe")
    )


def _haversine_km(lat1, lon1, lat2, lon2):
    rad = np.pi / 180
    a = (
        np.sin((lat2 - lat1) * rad / 2) ** 2
        + np.cos(lat1 * rad) * np.cos(lat2 * rad) * np.sin((lon2 - lon1) * rad / 2) ** 2
    )
    return 12742.0 * np.arcsin(np.sqrt(a))


def trace_parts(km: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Decide quais pontos formam o traçado e onde a linha quebra.

    Recebe os quilômetros conhecidos de um corredor, em ordem. Devolve, para
    cada ponto, o número da parte contínua a que ele pertence, ou -1 se a
    coordenada não serve (ausente ou fora do traçado).

    A coordenada de um km é a mediana de poucos boletins (metade dos trechos
    tem 5 ou menos), então pontos soltos a dezenas de quilômetros da rodovia
    são comuns. Dois filtros, nesta ordem:

    1. o ponto precisa estar perto da mediana dos vizinhos de até 10 km;
    2. andando em ordem de km, cada ponto precisa estar a uma distância em
       linha reta compatível com a distância pela rodovia. Se só ele destoa, é
       descartado. Se o seguinte também destoa, o ponto fica: a linha continua
       quando o salto é pequeno (marco quilométrico impreciso) e quebra em uma
       parte nova quando é grande (a quilometragem mudou de lugar).
    """
    parts = np.full(len(km), -1, dtype=int)
    idx = np.flatnonzero(~(np.isnan(lat) | np.isnan(lon)))
    if len(idx) == 0:
        return parts

    k, la, lo = km[idx], lat[idx], lon[idx]
    first = np.searchsorted(k, k - _MEDIAN_WINDOW_KM, side="left")
    last = np.searchsorted(k, k + _MEDIAN_WINDOW_KM, side="right")
    keep = np.ones(len(idx), dtype=bool)
    for i in range(len(idx)):
        if last[i] - first[i] >= 3:
            window = slice(first[i], last[i])
            off = _haversine_km(la[i], lo[i], np.median(la[window]), np.median(lo[window]))
            keep[i] = off <= _MAX_DEVIATION_KM
    idx = idx[keep]

    def follows(a: int, b: int, slack: float = _SLACK_KM) -> bool:
        reach = _STRETCH * (km[b] - km[a]) + slack
        return bool(_haversine_km(lat[a], lon[a], lat[b], lon[b]) <= reach)

    current = 0
    anchor: int | None = None
    for position, i in enumerate(idx.tolist()):
        if anchor is None or follows(anchor, i):
            parts[i], anchor = current, i
            continue
        following = int(idx[position + 1]) if position + 1 < len(idx) else None
        if following is not None and follows(anchor, following):
            continue  # só este ponto destoa: fora do traçado
        if not follows(anchor, i, _BREAK_SLACK_KM):
            current += 1
        parts[i], anchor = current, i
    return parts


def _smooth_trace(values: np.ndarray, radius: int = _TRACE_SMOOTH_KM) -> np.ndarray:
    """Média móvel centrada que encolhe perto das pontas, para elas não saírem do lugar."""
    n = len(values)
    padded = np.concatenate([[0.0], np.cumsum(values)])
    reach = np.minimum(np.minimum(np.arange(n), n - 1 - np.arange(n)), radius)
    first, last = np.arange(n) - reach, np.arange(n) + reach + 1
    return (padded[last] - padded[first]) / (last - first)


def corridor_track(known: pd.DataFrame) -> pd.DataFrame:
    """Quilômetros conhecidos de um corredor -> todos os quilômetros dele.

    Preenche os quilômetros sem acidente entre os conhecidos (contagem zero,
    coordenada interpolada), separa o corredor em partes contínuas e calcula a
    média móvel de cada coluna de ``VALUE_COLUMNS`` ao longo do km.
    """
    known = known.sort_values("km_segment").reset_index(drop=True)
    km = known["km_segment"].to_numpy()
    runs = np.concatenate([[0], np.cumsum(np.diff(km) > MAX_GAP_KM)])

    pieces = []
    next_part = 0
    for run in np.unique(runs):
        rows = known[runs == run]
        run_km = rows["km_segment"].to_numpy()
        dense = pd.DataFrame({"km_segment": np.arange(run_km[0], run_km[-1] + 1)})
        dense = dense.merge(
            rows[["km_segment", "municipio", *COUNT_COLUMNS, *EXPECTED_COLUMNS]],
            on="km_segment",
            how="left",
        )
        dense["known"] = dense["km_segment"].isin(run_km)
        dense["run"] = int(run)
        dense["municipio"] = dense["municipio"].ffill().bfill()
        dense[list(COUNT_COLUMNS)] = dense[list(COUNT_COLUMNS)].fillna(0).astype("int32")
        dense[list(EXPECTED_COLUMNS)] = dense[list(EXPECTED_COLUMNS)].fillna(0.0)
        rolling = dense[list(VALUE_COLUMNS)].rolling(
            2 * SMOOTH_RADIUS_KM + 1, center=True, min_periods=1
        )
        dense = dense.join(rolling.mean().add_suffix("_smooth"))

        lat = rows["latitude"].to_numpy(dtype=float)
        lon = rows["longitude"].to_numpy(dtype=float)
        parts = trace_parts(run_km, lat, lon)
        dense["part"] = -1
        dense["latitude"] = np.nan
        dense["longitude"] = np.nan
        for part in np.unique(parts[parts >= 0]):
            on_part = parts == part
            if on_part.sum() < 2:
                continue  # um ponto só não desenha linha
            inside = dense["km_segment"].between(run_km[on_part][0], run_km[on_part][-1])
            dense_km = dense.loc[inside, "km_segment"]
            for column, values in (("latitude", lat), ("longitude", lon)):
                traced = np.interp(dense_km, run_km[on_part], values[on_part])
                dense.loc[inside, column] = _smooth_trace(traced)
            dense.loc[inside, "part"] = next_part
            next_part += 1
        pieces.append(dense)

    out = pd.concat(pieces, ignore_index=True)
    out.insert(0, "uf", known["uf"].iloc[0])
    out.insert(1, "br", int(known["br"].iloc[0]))
    return out[list(_TRACK_COLUMNS)]


_TRACK_SCHEMA = (
    "uf string, br int, km_segment int, run int, part int, known boolean, "
    "latitude double, longitude double, municipio string, "
    + ", ".join(f"{name} int" for name in COUNT_COLUMNS)
    + ", "
    + ", ".join(f"{name} double" for name in EXPECTED_COLUMNS)
    + ", "
    + ", ".join(f"{name}_smooth double" for name in VALUE_COLUMNS)
)
_TRACK_COLUMNS = tuple(field.split()[0] for field in _TRACK_SCHEMA.split(", "))


def build_corridor_km(km_history: DataFrame, expected: DataFrame | None = None) -> DataFrame:
    """Uma linha por quilômetro de cada corredor ``(uf, br)``.

    ``expected`` é a previsão por trecho (``expected_by_segment``). Quilômetro
    sem histórico não está no universo do modelo e fica com previsão zero.
    """
    if expected is None:
        joined = km_history.select(
            "*", *[F.lit(None).cast("double").alias(name) for name in EXPECTED_COLUMNS]
        )
    else:
        joined = km_history.join(expected, "segment_id", "left")
    columns = [
        "uf",
        "br",
        "km_segment",
        "latitude",
        "longitude",
        "municipio",
        *COUNT_COLUMNS,
        *EXPECTED_COLUMNS,
    ]
    return joined.select(*columns).groupBy("uf", "br").applyInPandas(corridor_track, _TRACK_SCHEMA)


def _weighted_gini(rate: np.ndarray, weight: np.ndarray) -> float:
    """Gini de uma taxa por bloco, com o tamanho do bloco como peso."""
    total = float((rate * weight).sum())
    if total <= 0:
        return 0.0
    order = np.argsort(rate)
    share_km = np.cumsum(weight[order]) / weight.sum()
    share_events = np.cumsum((rate * weight)[order]) / total
    previous = np.concatenate([[0.0], share_events[:-1]])
    widths = np.diff(np.concatenate([[0.0], share_km]))
    return float(1 - ((share_events + previous) * widths).sum())


def concentration(
    events: np.ndarray, block_km: np.ndarray, seed: int, draws: int = 200
) -> dict[str, float]:
    """Quão concentrados estão os eventos ao longo do corredor.

    ``gini`` mede a desigualdade da taxa por km entre os blocos. Sozinho ele
    engana: com poucos eventos, espalhá-los ao acaso já dá um Gini alto. Por
    isso ``gini_uniform`` é o Gini esperado se o mesmo número de eventos
    caísse em quilômetros sorteados, e o índice é o que sobra:

    ``concentration = (gini - gini_uniform) / (1 - gini_uniform)``

    0 quer dizer "tão espalhado quanto o acaso permite"; 1, "tudo num bloco".
    ``half_extent_share`` é a leitura direta: a fração da extensão, tomando os
    piores blocos primeiro, que junta metade dos eventos.
    """
    events = np.asarray(events, dtype=float)
    block_km = np.asarray(block_km, dtype=float)
    total, extent = events.sum(), block_km.sum()
    if total <= 0:
        nan = float("nan")
        return {"gini": nan, "gini_uniform": nan, "concentration": nan, "half_extent_share": nan}

    gini = _weighted_gini(events / block_km, block_km)
    rng = np.random.default_rng(seed)
    simulated = rng.multinomial(int(total), block_km / extent, size=draws)
    gini_uniform = float(np.mean([_weighted_gini(row / block_km, block_km) for row in simulated]))
    index = (gini - gini_uniform) / (1 - gini_uniform) if gini_uniform < 1 else 0.0

    worst_first = np.argsort(-(events / block_km), kind="stable")
    reached = int(np.argmax(np.cumsum(events[worst_first]) >= total / 2))
    half = float(block_km[worst_first][: reached + 1].sum() / extent)
    return {
        "gini": gini,
        "gini_uniform": gini_uniform,
        "concentration": float(np.clip(index, 0.0, 1.0)),
        "half_extent_share": half,
    }


def classify_pattern(extent_km: float, severe: float, index: float) -> str:
    """Formato do risco ao longo do corredor. Não diz se ele é alto ou baixo."""
    if extent_km < MIN_EXTENT_KM or severe < MIN_SEVERE or np.isnan(index):
        return "sem_base"
    if index < SPREAD_BELOW:
        return "ponta_a_ponta"
    if index > CONCENTRATED_ABOVE:
        return "pontos_criticos"
    return "misto"


def trend(recent: float, previous: float) -> tuple[float | None, float | None, str]:
    """Últimos 12 meses contra os 12 anteriores: variação, z e rótulo.

    O z trata as duas contagens como Poisson: ``(a - b) / sqrt(a + b)``. Só
    vira "alta" ou "queda" quando a diferença passa de 1,96 desvios; contagem
    pequena oscila sozinha e fica como "estável" ou "sem base".
    """
    if recent + previous < MIN_TREND_EVENTS:
        return None, None, "sem_base"
    z = (recent - previous) / np.sqrt(recent + previous)
    change = (recent - previous) / previous if previous > 0 else None
    label = "alta" if z >= _TREND_Z else "queda" if z <= -_TREND_Z else "estavel"
    return change, float(z), label


def summarize_corridor(track: pd.DataFrame, block_median_rate: float) -> dict[str, object]:
    """Indicadores de um corredor a partir dos quilômetros dele.

    ``track`` pode ser um corredor ``(uf, br)`` ou a rodovia inteira (todas as
    UFs de uma BR). ``block_median_rate`` é a taxa mediana nacional de
    acidentes graves por km nos blocos de 10 km, em 36 meses.
    """
    extent = len(track)
    out: dict[str, object] = {
        "extent_km": extent,
        "known_km": int(track["known"].sum()),
        "km_min": int(track["km_segment"].min()),
        "km_max": int(track["km_segment"].max()),
        "n_parts": int(track.loc[track["part"] >= 0, ["uf", "part"]].drop_duplicates().shape[0]),
    }
    sums = track[[*COUNT_COLUMNS, *EXPECTED_COLUMNS]].sum()
    for name in COUNT_COLUMNS:
        out[name] = int(sums[name])
    for name in EXPECTED_COLUMNS:
        out[name] = float(sums[name])

    per_100km = 100.0 / extent
    for sev in SEVERITIES:
        out[f"{sev}_12m_per_100km_year"] = float(sums[f"{sev}_12m"] * per_100km)
        out[f"{sev}_36m_per_100km_year"] = float(sums[f"{sev}_36m"] * per_100km / 3)
        change, z, label = trend(float(sums[f"{sev}_12m"]), float(sums[f"{sev}_prev12m"]))
        out[f"trend_{sev}_change"], out[f"trend_{sev}_z"], out[f"trend_{sev}"] = change, z, label
    for name in EXPECTED_COLUMNS:
        out[f"{name}_per_100km"] = float(sums[name] * per_100km)

    victims = float(sums["victims_36m"])
    out["severe_share"] = float(sums["severe_36m"] / victims) if victims else None
    out["deaths_per_100_accidents"] = float(100 * sums["deaths_36m"] / victims) if victims else None

    blocks = (
        track.assign(block=track["km_segment"] // BLOCK_KM)
        .groupby(["uf", "block"], sort=True)
        .agg(km=("km_segment", "size"), severe=("severe_36m", "sum"))
    )
    events = blocks["severe"].to_numpy(dtype=float)
    block_km = blocks["km"].to_numpy(dtype=float)
    seed = zlib.crc32(f"{track['br'].iloc[0]}|{'|'.join(sorted(track['uf'].unique()))}".encode())
    measures = concentration(events, block_km, seed)
    for name, value in measures.items():
        out[name] = None if np.isnan(value) else value
    rate = events / block_km
    out["extent_above_median_share"] = float(block_km[rate > block_median_rate].sum() / extent)
    out["extent_without_severe_share"] = float(block_km[events == 0].sum() / extent)
    out["pattern"] = classify_pattern(extent, float(sums["severe_36m"]), measures["concentration"])
    return out


_SUMMARY_FIELDS: dict[str, str] = {
    "extent_km": "int",
    "known_km": "int",
    "km_min": "int",
    "km_max": "int",
    "n_parts": "int",
    **{name: "long" for name in COUNT_COLUMNS},
    **{name: "double" for name in EXPECTED_COLUMNS},
    **{
        f"{sev}_{period}_per_100km_year": "double"
        for sev in SEVERITIES
        for period in ("12m", "36m")
    },
    **{f"trend_{sev}_change": "double" for sev in SEVERITIES},
    **{f"trend_{sev}_z": "double" for sev in SEVERITIES},
    **{f"trend_{sev}": "string" for sev in SEVERITIES},
    **{f"{name}_per_100km": "double" for name in EXPECTED_COLUMNS},
    "severe_share": "double",
    "deaths_per_100_accidents": "double",
    "gini": "double",
    "gini_uniform": "double",
    "concentration": "double",
    "half_extent_share": "double",
    "extent_above_median_share": "double",
    "extent_without_severe_share": "double",
    "pattern": "string",
}
_SUMMARY_SCHEMA = "level string, corridor_id string, uf string, br int, ufs string, " + ", ".join(
    f"{name} {kind}" for name, kind in _SUMMARY_FIELDS.items()
)
_SUMMARY_COLUMNS = ("level", "corridor_id", "uf", "br", "ufs", *_SUMMARY_FIELDS)
# Taxa por km de cada camada do mapa, a mesma em que ``<coluna>_smooth`` está.
RATE_COLUMNS = {
    **{f"{sev}_12m": f"{sev}_12m_per_100km_year" for sev in SEVERITIES},
    **{f"{sev}_36m": f"{sev}_36m_per_100km_year" for sev in SEVERITIES},
    **{name: f"{name}_per_100km" for name in EXPECTED_COLUMNS},
}


def block_median_rate(corridor_km: DataFrame) -> float:
    """Taxa mediana de acidentes graves por km, em 36 meses, nos blocos de 10 km do país."""
    blocks = corridor_km.groupBy(
        "uf", "br", F.floor(F.col("km_segment") / BLOCK_KM).alias("block")
    ).agg((F.sum("severe_36m") / F.count("*")).alias("rate"))
    return float(one_row(blocks.agg(F.expr("percentile(rate, 0.5)")))[0] or 0.0)


def build_corridors(corridor_km: DataFrame) -> DataFrame:
    """Uma linha por corredor, em dois níveis: ``uf`` (BR-251/MG) e ``br`` (BR-251).

    Além dos indicadores de ``summarize_corridor``, cada camada do mapa ganha
    ``<camada>_rel``: a taxa por km do corredor dividida pela taxa por km de
    toda a malha. É a escala de cor do mapa.
    """
    median = block_median_rate(corridor_km)

    def summarize(level: str):
        def run(track: pd.DataFrame) -> pd.DataFrame:
            ufs = sorted(track["uf"].unique())
            br = int(track["br"].iloc[0])
            uf = ufs[0] if level == "uf" else None
            row = {
                "level": level,
                "corridor_id": corridor_id(br, uf),
                "uf": uf,
                "br": br,
                "ufs": ",".join(ufs),
                **summarize_corridor(track, median),
            }
            return pd.DataFrame([row])[list(_SUMMARY_COLUMNS)]

        return run

    by_uf = corridor_km.groupBy("uf", "br").applyInPandas(summarize("uf"), _SUMMARY_SCHEMA)
    by_br = corridor_km.groupBy("br").applyInPandas(summarize("br"), _SUMMARY_SCHEMA)
    both = by_uf.unionByName(by_br)

    # Média nacional por km: soma de todos os corredores (nível uf) sobre a
    # extensão total. Vale para os dois níveis.
    totals = by_uf.agg(
        F.sum("extent_km").alias("_extent"),
        *[F.sum(name).alias(f"_{name}") for name in RATE_COLUMNS],
    )
    relative = [
        F.when(
            F.col(f"_{name}") > 0,
            (F.col(name) / F.col("extent_km")) / (F.col(f"_{name}") / F.col("_extent")),
        ).alias(f"{name}_rel")
        for name in RATE_COLUMNS
    ]
    return both.crossJoin(F.broadcast(totals)).select(*_SUMMARY_COLUMNS, *relative)


def build_corridor_time_matrix(
    accidents: DataFrame, scores: DataFrame | None, ref_month: dt.date
) -> DataFrame:
    """Dia da semana x janela de cada corredor: o histórico de 36 meses e a previsão.

    ``dow`` vai de 1 (segunda) a 7 (domingo), como no calendário. A previsão é
    a soma das probabilidades das células daquele dia da semana e janela no
    mês previsto; ``n_days`` diz quantos dias entraram na soma (um mês tem 4
    ou 5 de cada).
    """
    iso_dow = (F.dayofweek("date") + 5) % 7 + 1
    newest, oldest = PERIODS["36m"]
    acc = (
        label_accidents(accidents)
        .where(F.col("has_victims") & (F.col("occurred_date") < F.lit(ref_month)))
        .withColumn(
            "months_back",
            F.months_between(F.lit(ref_month), F.trunc("occurred_date", "month")).cast("int"),
        )
        .where(F.col("months_back").between(newest, oldest))
        .withColumnRenamed("occurred_date", "date")
    )
    keys = ["uf", "br", "dow", "window"]
    history = (
        acc.withColumn("dow", iso_dow)
        .groupBy(*keys)
        .agg(
            F.count("*").alias("victims_36m"),
            F.sum(F.col("is_severe").cast("int")).alias("severe_36m"),
            F.sum("mortos").alias("deaths_36m"),
        )
    )
    if scores is None:
        matrix = history.select(
            "*",
            F.lit(0.0).alias("expected_victims"),
            F.lit(0.0).alias("expected_severe"),
            F.lit(0).alias("n_days"),
        )
    else:
        parts = F.split("segment_id", "-")
        forecast = (
            scores.withColumn("uf", parts[0])
            .withColumn("br", parts[1].cast("int"))
            .withColumn("dow", iso_dow)
            .groupBy(*keys)
            .agg(
                F.sum("risk").alias("expected_victims"),
                F.sum("risk_severe").alias("expected_severe"),
                F.countDistinct("date").cast("int").alias("n_days"),
            )
        )
        matrix = history.join(forecast, keys, "full")
    values = ["victims_36m", "severe_36m", "deaths_36m", "expected_victims", "expected_severe"]
    filled = matrix.fillna(0, subset=[*values, "n_days"])

    by_uf = filled.select(
        F.lit("uf").alias("level"),
        F.format_string("BR-%03d/%s", "br", "uf").alias("corridor_id"),
        *keys[1:],
        *values,
        "n_days",
    )
    by_br = (
        filled.groupBy("br", "dow", "window")
        .agg(*[F.sum(v).alias(v) for v in values], F.max("n_days").alias("n_days"))
        .select(
            F.lit("br").alias("level"),
            F.format_string("BR-%03d", "br").alias("corridor_id"),
            "br",
            "dow",
            "window",
            *values,
            "n_days",
        )
    )
    return by_uf.unionByName(by_br)
