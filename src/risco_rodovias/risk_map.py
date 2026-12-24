"""Mapa do risco previsto: um HTML único, com os dados embutidos.

O mapa mostra **risco relativo**: a probabilidade prevista para o trecho,
dividida pela média de todas as células do mês. Probabilidade absoluta de uma
janela de 6 horas é da ordem de 0,1% e não diz nada a quem olha; "8 vezes a
média" diz.

São duas camadas, uma por alvo do modelo: acidente com vítima e acidente grave
ou fatal. Cada uma é relativa à média do próprio alvo.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from risco_rodovias.gold import N_WINDOWS

_MONTHS = (
    "janeiro", "fevereiro", "março", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
)  # fmt: skip
_PLACEHOLDER = "/*__DATA__*/null"
# Camadas do mapa: prefixo das colunas de risco relativo -> coluna de
# probabilidade em gold.risk_scores. A ordem é a do molde HTML.
LAYERS = {"r": "risk", "s": "risk_severe"}
# Histórico do trecho mostrado ao passar o mouse, na ordem do molde HTML.
HISTORY_COLUMNS = (
    "hist_victims_12m",
    "hist_severe_36m",
    "hist_deaths_36m",
    "hist_serious_injuries_36m",
    "hist_frontal_36m",
    "hist_pedestrian_36m",
)
N_SLOTS = 2 * N_WINDOWS


def segment_risk(
    scores: DataFrame, calendar: DataFrame, segments: DataFrame, features: DataFrame
) -> DataFrame:
    """Risco relativo médio por trecho, tipo de dia e janela, para cada camada.

    São 8 colunas por camada: ``r0..r7`` (com vítima) e ``s0..s7`` (grave ou
    fatal). O índice é ``d * 4 + w``: ``d`` = 0 dia útil, 1 fim de semana ou
    feriado; ``w`` = janela.
    """
    means = scores.agg(*[F.avg(col).alias(col) for col in LAYERS.values()]).first()
    day_type = (F.col("is_weekend") | F.col("is_holiday")).cast("int")
    slot = day_type * N_WINDOWS + F.col("window")
    relative = (
        scores.join(F.broadcast(calendar.select("date", "is_weekend", "is_holiday")), "date")
        .withColumn("slot", slot)
        .groupBy("segment_id")
        .pivot("slot", list(range(N_SLOTS)))
        .agg(
            *[F.avg(F.col(col) / F.lit(means[col])).alias(prefix) for prefix, col in LAYERS.items()]
        )
    )
    # Com mais de uma agregação o pivot nomeia as colunas como "<slot>_<alias>".
    renamed = relative.select(
        "segment_id",
        *[
            F.col(f"{i}_{prefix}").alias(f"{prefix}{i}")
            for prefix in LAYERS
            for i in range(N_SLOTS)
        ],
    )
    ref_month = features.agg(F.max("ref_month")).first()[0]
    history = features.where(F.col("ref_month") == F.lit(ref_month)).select(
        "segment_id", *HISTORY_COLUMNS
    )
    return (
        renamed.join(
            segments.select("segment_id", "latitude", "longitude", "municipio"), "segment_id"
        )
        .join(history, "segment_id")
        .where(F.col("latitude").isNotNull())
    )


def write_map(segment_risk_df: DataFrame, ref_month, out_path: Path) -> int:
    """Grava o HTML e devolve quantos trechos entraram.

    Cada trecho vira uma lista, para o arquivo ficar pequeno:
    ``[lon, lat, trecho, município, *HISTORY_COLUMNS, r0..r7, s0..s7]``.
    """
    slots = [f"{prefix}{i}" for prefix in LAYERS for i in range(N_SLOTS)]
    rows = [
        [
            round(r["longitude"], 5),
            round(r["latitude"], 5),
            r["segment_id"],
            (r["municipio"] or "").title(),
            *[int(r[col]) for col in HISTORY_COLUMNS],
            *[round(r[s] or 0.0, 2) for s in slots],
        ]
        for r in segment_risk_df.collect()
    ]
    payload = {
        "month_label": f"{_MONTHS[ref_month.month - 1]} de {ref_month.year}",
        # Posição, em cada linha, onde termina o histórico e começa o risco.
        "risk_start": 4 + len(HISTORY_COLUMNS),
        "rows": rows,
    }
    template = (
        resources.files("risco_rodovias").joinpath("conf", "map_template.html").read_text("utf-8")
    )
    if _PLACEHOLDER not in template:
        raise RuntimeError("O molde do mapa perdeu o marcador de dados.")
    # "</" não pode aparecer cru dentro de <script>: um nome de município com
    # essa sequência fecharia a tag.
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(template.replace(_PLACEHOLDER, data), "utf-8")
    return len(rows)
