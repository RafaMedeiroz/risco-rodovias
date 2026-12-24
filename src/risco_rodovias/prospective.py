"""Validação prospectiva: a previsão publicada para o mês M contra o que a PRF registrou em M.

A avaliação de ``training.py`` é retrospectiva: o modelo é treinado até 2023 e
medido em anos que já existiam quando as features foram escolhidas. Ela mede
bem, mas não é o teste mais duro. O teste mais duro é publicar a previsão
antes de o mês acontecer e conferir depois, sem poder mudar nada.

Duas peças:

``archive_forecast``  guarda cada previsão publicada em ``gold.forecasts``,
                      com a versão do modelo, a data de publicação e até que
                      dia iam os dados. Uma previsão só é aceita enquanto o mês
                      dela ainda não está nos dados.
``verify``            quando o arquivo da PRF com o mês M chega, junta a
                      previsão arquivada com os acidentes de M e mede as mesmas
                      métricas da avaliação, contra os mesmos baselines.

A grade de verificação é a grade inteira do mês (todas as células de todos os
trechos do universo), sem amostragem: cada linha vale por uma célula.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from risco_rodovias import gold, model
from risco_rodovias.config import Settings
from risco_rodovias.spark import one_row, read_table, table_exists, write_table

FORECASTS = "forecasts"
# Colunas de histórico de que os baselines precisam.
_BASELINE_COLUMNS = (
    "hist_victims_12m",
    "hist_same_window_12m",
    "hist_same_window_36m",
    "hist_severe_36m",
    "hist_severe_same_window_36m",
    "history_months",
)


class ForecastNotVerifiable(RuntimeError):
    """Não há como conferir: falta a previsão arquivada ou o dado do mês."""


def last_day(month: dt.date) -> dt.date:
    next_month = (month.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return next_month - dt.timedelta(days=1)


def archive_forecast(
    scores: DataFrame,
    settings: Settings,
    ref_month: dt.date,
    model_version: str,
    data_through: dt.date,
    published_at: dt.datetime | None = None,
) -> None:
    """Guarda a previsão do mês em ``gold.forecasts``.

    Rodar de novo com a mesma versão de modelo troca a previsão dela; outra
    versão é somada ao lado, e as duas serão conferidas. Recusa previsão de um
    mês que já está nos dados: isso seria ajuste, não previsão.
    """
    if data_through >= ref_month:
        raise ValueError(
            f"Os dados já vão até {data_through}: {ref_month:%Y-%m} não é mais o futuro."
        )
    published_at = published_at or dt.datetime.now(dt.UTC)
    archived = scores.select(
        "segment_id",
        "date",
        "window",
        "risk",
        "risk_severe",
        F.lit(ref_month).alias("ref_month"),
        F.lit(model_version).alias("model_version"),
        F.lit(published_at.strftime("%Y-%m-%d %H:%M:%S")).cast("timestamp").alias("published_at"),
        F.lit(data_through).alias("data_through"),
    )
    write_table(
        archived,
        settings,
        "gold",
        FORECASTS,
        partition_by=["ref_month"],
        replace_where=f"ref_month = '{ref_month}' AND model_version = '{model_version}'",
    )


def verification_frame(
    forecast: DataFrame, accidents: DataFrame, features: DataFrame, calendar: DataFrame
) -> DataFrame:
    """Previsão de um mês e uma versão + o que aconteceu + o histórico dos baselines."""
    month = one_row(forecast.agg(F.min("ref_month")))[0]
    happened = (
        gold.label_accidents(accidents)
        .where(F.col("has_victims") & (F.trunc("occurred_date", "month") == F.lit(month)))
        .groupBy("segment_id", F.col("occurred_date").alias("date"), "window")
        .agg(F.lit(1).alias("y"), F.max(F.col("is_severe").cast("int")).alias("y_severe"))
    )
    cells = forecast.select("segment_id", "ref_month", "date", "window", "risk", "risk_severe")
    return (
        gold.attach_features(cells, features, calendar)
        .join(happened, ["segment_id", "date", "window"], "left")
        .select(
            F.xxhash64("segment_id").alias("segment"),
            "date",
            "window",
            "risk",
            "risk_severe",
            F.coalesce("y", F.lit(0)).cast("int").alias("y"),
            F.coalesce("y_severe", F.lit(0)).cast("int").alias("y_severe"),
            *[F.col(name).cast("float").alias(name) for name in _BASELINE_COLUMNS],
        )
    )


def _outside_universe(forecast: DataFrame, accidents: DataFrame, month: dt.date) -> int:
    """Acidentes com vítima do mês em trechos que a previsão não cobria."""
    happened = gold.label_accidents(accidents).where(
        F.col("has_victims") & (F.trunc("occurred_date", "month") == F.lit(month))
    )
    covered = forecast.select("segment_id").distinct()
    return happened.join(F.broadcast(covered), "segment_id", "left_anti").count()


def _baselines(target: model.Target, report: dict | None) -> list[model.RateBaseline]:
    """Os baselines da avaliação, com a taxa e o pseudo-contador que ela escolheu."""
    if report is None:
        return []
    rates = {t.label: report["targets"][t.name]["train_base_rate"] for t in model.TARGETS}
    pseudo = report["targets"][target.name].get("baseline_pseudo_counts", {})
    return [
        replace(baseline, pseudo=float(pseudo.get(baseline.name, baseline.pseudo)))
        for baseline in model.baselines(target, rates)
    ]


def verify(
    spark: SparkSession,
    settings: Settings,
    month: dt.date | None = None,
    allow_partial: bool = False,
    n_boot: int = 200,
) -> list[dict]:
    """Confere cada versão de previsão arquivada para ``month``. Uma entrada por versão.

    Sem ``month``, usa o mês arquivado mais antigo que os dados já cobrem.
    """
    if not table_exists(settings, "gold", FORECASTS):
        raise ForecastNotVerifiable("Não há previsão arquivada. Rode `risco score` antes.")
    forecasts = read_table(spark, settings, "gold", FORECASTS)
    accidents = read_table(spark, settings, "silver", "accidents")
    data_through = one_row(accidents.agg(F.max("occurred_date")))[0]

    archived = sorted(r["ref_month"] for r in forecasts.select("ref_month").distinct().collect())
    if month is None:
        covered = [m for m in archived if last_day(m) <= data_through]
        month = covered[0] if covered else archived[0]
    if month not in archived:
        raise ForecastNotVerifiable(
            f"Não há previsão arquivada para {month:%Y-%m}. Meses arquivados: "
            + ", ".join(f"{m:%Y-%m}" for m in archived)
        )
    if data_through < month:
        raise ForecastNotVerifiable(
            f"Os dados vão até {data_through}; o mês {month:%Y-%m} ainda não chegou. "
            "Rode `risco ingest` quando a PRF publicar o arquivo do ano e repita a conferência."
        )
    if data_through < last_day(month) and not allow_partial:
        raise ForecastNotVerifiable(
            f"O mês {month:%Y-%m} está incompleto (dados até {data_through}). "
            "Espere o mês fechar ou use --allow-partial."
        )

    features = read_table(spark, settings, "gold", "segment_month_features")
    calendar = gold.build_calendar(spark, month, last_day(month))
    report_path = settings.data_root / "models" / "report.json"
    report = json.loads(report_path.read_text("utf-8")) if report_path.exists() else None

    of_month = forecasts.where(F.col("ref_month") == F.lit(month))
    results = []
    for version in sorted(r[0] for r in of_month.select("model_version").distinct().collect()):
        forecast = of_month.where(F.col("model_version") == version)
        # Como texto, no fuso da sessão (UTC): o Python converteria para o fuso da máquina.
        meta = one_row(
            forecast.select(
                F.col("published_at").cast("string").alias("published_at"), "data_through"
            )
        )
        # Só conta como dado do mês o que chegou até onde os dados alcançam.
        seen = forecast.where(F.col("date") <= F.lit(data_through))
        table = verification_frame(seen, accidents, features, calendar).toPandas()
        # Os baselines empatam em milhares de células e o desempate é por
        # sorteio sobre a posição da linha. O Spark não garante a ordem, então
        # a tabela é ordenada pela célula: conferir de novo dá o mesmo número.
        table = table.sort_values(["segment", "date", "window"], kind="stable", ignore_index=True)
        weight = np.ones(len(table))
        result = {
            "month": f"{month:%Y-%m}",
            "model_version": version,
            "published_at": str(meta["published_at"]),
            "forecast_data_through": str(meta["data_through"]),
            "verified_with_data_through": str(data_through),
            "partial_month": bool(data_through < last_day(month)),
            "cells": int(len(table)),
            "victim_accidents_outside_universe": _outside_universe(forecast, accidents, month),
            "targets": {},
        }
        for target in model.TARGETS:
            y = table[target.label].to_numpy()
            if y.sum() == 0:
                continue
            predictions = {"modelo": table[target.score_col].to_numpy()}
            for baseline in _baselines(target, report):
                predictions[baseline.name] = baseline.predict(table)
            metrics = {name: model.evaluate(y, p, weight) for name, p in predictions.items()}
            best = max(
                (name for name in predictions if name != "modelo"),
                key=lambda name: metrics[name]["capture_at_10"],
                default=None,
            )
            result["targets"][target.name] = {
                "positives": int(y.sum()),
                "metrics": metrics,
                "best_baseline": best,
                "intervals": model.bootstrap_intervals(
                    y, weight, table["segment"].to_numpy(), predictions, best, n_boot
                ),
            }
        results.append(result)

    out_dir = settings.data_root / "models" / "prospective"
    out_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        name = f"{result['month']}__{_slug(result['model_version'])}.json"
        Path(out_dir / name).write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    return results


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in text)
