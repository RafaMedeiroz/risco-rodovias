from __future__ import annotations

import datetime as dt
import json

import pytest

from risco_rodovias import gold, prospective
from risco_rodovias.config import Settings
from risco_rodovias.spark import read_table, write_table

D = dt.date
NOV = D(2026, 11, 1)
ACCIDENTS = (
    "segment_id string, uf string, br int, km_segment int, occurred_date date, "
    "occurred_hour int, severity string, mortos int, feridos_graves int, tipo_acidente string, "
    "is_urban boolean, tipo_pista string, tracado_via string"
)
SCORES = "segment_id string, date date, window int, risk double, risk_severe double"


def accident(km, date, hour=20, severity="leve"):
    return (f"SP-116-{km:04d}", "SP", 116, km, date, hour, severity, 0, 0, "Colisão frontal",
            True, "Simples", "Reta")  # fmt: skip


def history():
    """km 10 perigoso à noite, km 11 calmo: dados até outubro de 2026."""
    rows = [accident(10, D(2025, 1 + i % 12, 5 + i % 20)) for i in range(30)]
    rows += [accident(11, D(2025, 3, 3), hour=9), accident(11, D(2026, 10, 30), hour=9)]
    return rows


def november():
    """O que a PRF registrou em novembro: três no km 10 à noite, um fora do universo."""
    return [
        accident(10, D(2026, 11, 3), severity="grave"),
        accident(10, D(2026, 11, 14)),
        accident(10, D(2026, 11, 30)),
        accident(99, D(2026, 11, 8)),  # trecho que nunca tinha tido acidente
    ]


def forecast(spark, good=True):
    """Previsão da grade de novembro: o modelo bom sabe que o risco é o km 10 à noite."""
    rows = []
    for km in (10, 11):
        for day in range(1, 31):
            for window in range(4):
                risky = km == 10 and window == 3
                risk = (0.1 if risky else 0.001) if good else (0.001 if risky else 0.1)
                rows.append((f"SP-116-{km:04d}", D(2026, 11, day), window, risk, risk / 3))
    return spark.createDataFrame(rows, SCORES)


@pytest.fixture
def lake(spark, tmp_path):
    settings = Settings(data_root=tmp_path)
    accidents = spark.createDataFrame(history(), ACCIDENTS)
    write_table(accidents, settings, "silver", "accidents")
    write_table(
        gold.build_segment_month_features(accidents),
        settings,
        "gold",
        "segment_month_features",
        partition_by=["ref_month"],
    )
    published = dt.datetime(2026, 11, 1, 6, 0, tzinfo=dt.UTC)
    prospective.archive_forecast(forecast(spark), settings, NOV, "bom", D(2026, 10, 30), published)
    prospective.archive_forecast(
        forecast(spark, good=False), settings, NOV, "ruim", D(2026, 10, 30), published
    )
    return settings


def test_archive_keeps_one_forecast_per_month_and_model_version(spark, lake):
    archived = read_table(spark, lake, "gold", "forecasts")
    assert archived.count() == 2 * 240
    row = archived.where("model_version = 'bom'").selectExpr(
        "ref_month", "data_through", "cast(published_at as string) as published_at"
    )
    assert row.first().asDict() == {
        "ref_month": NOV,
        "data_through": D(2026, 10, 30),
        "published_at": "2026-11-01 06:00:00",  # UTC, seja qual for o fuso da máquina
    }

    # Republicar a mesma versão troca a previsão dela e não mexe na outra.
    prospective.archive_forecast(forecast(spark, good=False), lake, NOV, "bom", D(2026, 10, 30))
    archived = read_table(spark, lake, "gold", "forecasts")
    assert archived.count() == 2 * 240
    assert archived.where("model_version = 'bom'").agg({"risk": "max"}).first()[0] == 0.1

    # Mês que já está nos dados não é mais previsão.
    with pytest.raises(ValueError, match="não é mais o futuro"):
        prospective.archive_forecast(forecast(spark), lake, NOV, "tardio", D(2026, 11, 2))


def test_verification_waits_for_the_data_of_the_month(spark, lake):
    with pytest.raises(prospective.ForecastNotVerifiable, match="2026-11 ainda não chegou"):
        prospective.verify(spark, lake)
    with pytest.raises(prospective.ForecastNotVerifiable, match="Não há previsão arquivada para"):
        prospective.verify(spark, lake, D(2026, 12, 1))

    # Chega um arquivo com o mês pela metade.
    partial = spark.createDataFrame(history() + november()[:2], ACCIDENTS)
    write_table(partial, lake, "silver", "accidents")
    with pytest.raises(prospective.ForecastNotVerifiable, match="incompleto"):
        prospective.verify(spark, lake, NOV)
    (result, _) = prospective.verify(spark, lake, NOV, allow_partial=True, n_boot=20)
    assert result["partial_month"] and result["cells"] == 2 * 14 * 4  # só os dias já cobertos


def test_verification_scores_each_archived_model_against_what_happened(spark, lake):
    write_table(
        spark.createDataFrame(history() + november(), ACCIDENTS), lake, "silver", "accidents"
    )
    (lake.data_root / "models").mkdir()
    report = {
        "targets": {
            "vitima": {"train_base_rate": 0.01, "baseline_pseudo_counts": {}},
            "grave": {"train_base_rate": 0.003, "baseline_pseudo_counts": {}},
        }
    }
    (lake.data_root / "models" / "report.json").write_text(json.dumps(report))

    good, bad = prospective.verify(spark, lake, n_boot=20)  # sem mês: o mais antigo já coberto

    assert (good["model_version"], bad["model_version"]) == ("bom", "ruim")
    assert good["month"] == "2026-11" and good["cells"] == 240 and not good["partial_month"]
    assert good["forecast_data_through"] == "2026-10-30"
    assert good["published_at"] == "2026-11-01 06:00:00"
    assert good["verified_with_data_through"] == "2026-11-30"
    # O acidente no km 99 não podia ser previsto: é contado à parte.
    assert good["victim_accidents_outside_universe"] == 1

    victims = good["targets"]["vitima"]
    assert victims["positives"] == 3 and good["targets"]["grave"]["positives"] == 1
    # As 30 células "km 10 à noite" são 12,5% da grade e contêm os três acidentes.
    assert victims["metrics"]["modelo"]["capture_at_10"] > 0.5
    assert victims["metrics"]["modelo"]["avg_precision"] == pytest.approx(0.1)
    assert bad["targets"]["vitima"]["metrics"]["modelo"]["capture_at_10"] == 0.0
    # Os baselines da avaliação entram com o histórico do retrato de novembro.
    assert victims["best_baseline"] == "historico_trecho_janela_12m"
    assert victims["metrics"]["historico_trecho_janela_12m"]["capture_at_10"] > 0.5
    assert "capture_at_10" in victims["intervals"]["modelo"]
    # Conferir de novo dá os mesmos números: a ordem das linhas é fixada antes do desempate.
    again, _ = prospective.verify(spark, lake, n_boot=20)
    for target, section in good["targets"].items():
        assert again["targets"][target]["metrics"] == section["metrics"]
    saved = sorted(p.name for p in (lake.data_root / "models" / "prospective").iterdir())
    assert saved == ["2026-11__bom.json", "2026-11__ruim.json"]
