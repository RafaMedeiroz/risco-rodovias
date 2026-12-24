from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import pytest

from risco_rodovias import gold, model, training
from risco_rodovias.config import Settings
from risco_rodovias.spark import read_table, write_table

from .conftest import synthetic_split

VICTIM_ROWS = [
    "historico_trecho_12m",
    "historico_trecho_janela_12m",
    "historico_trecho_janela_36m",
    "modelo_linear",
    "modelo_sem_tempo",
    "modelo_sem_vizinhos",
    "modelo_sem_tempo_nem_vizinhos",
    "modelo_sem_recalibrar",
    "modelo",
]
SEVERE_ROWS = [
    "historico_grave_trecho_36m",
    "historico_grave_trecho_janela_36m",
    "historico_vitima_trecho_janela_36m",
    "modelo_vitima_reescalado",
    "modelo_linear",
    "modelo_sem_recalibrar",
    "modelo",
]


def test_scoring_sample_brings_every_year_to_the_training_sampling_rate():
    data = {
        "train": synthetic_split(1, 3_000, dt.date(2023, 6, 1)),
        **{
            split: synthetic_split(seed, 3_000, dt.date(2024 + i, 6, 1))
            for i, (split, seed) in enumerate(zip(training.EVAL_SPLITS, (2, 3, 4), strict=True))
        },
    }
    sample = training.scoring_sample(data)
    recent = sample[sample["date"] >= dt.date(2024, 1, 1)]
    original = pd.concat([data[split] for split in training.EVAL_SPLITS])

    # Todos os positivos ficam; dos negativos, só os que o treino teria sorteado.
    assert recent["y"].sum() == original["y"].sum()
    assert (recent.loc[recent["y"] == 0, "sample_bucket"] < 50).all()
    assert set(sample.loc[sample["y"] == 0, "weight"]) == {20.0}
    assert len(recent) < len(original) / 2
    # Os pesos continuam representando a grade inteira (com o ruído do sorteio).
    assert recent["weight"].sum() == pytest.approx(original["weight"].sum(), rel=0.1)
    # Os períodos de avaliação não são alterados.
    assert set(data["test"].loc[data["test"]["y"] == 0, "weight"]) == {4.0}


def test_linear_sample_keeps_every_positive_and_reweights_the_negatives(splits):
    train = splits["train"]
    sample = training.linear_sample(train)

    assert sample["y"].sum() == train["y"].sum()
    # O treino de mentira guarda 50 dos 1000 baldes de hash; um quinto deles são 10.
    assert (sample.loc[sample["y"] == 0, "sample_bucket"] < 10).all()
    assert set(sample.loc[sample["y"] == 0, "weight"]) == {100.0}
    assert sample["weight"].sum() == pytest.approx(train["weight"].sum(), rel=0.15)
    assert set(train.loc[train["y"] == 0, "weight"]) == {20.0}  # o original não muda


def test_training_reports_each_target_against_baselines_ablations_and_a_linear_model(report):
    result, _ = report
    assert list(result["targets"]) == ["vitima", "grave"]
    assert result["features"] == list(gold.FEATURES)
    assert set(result["feature_groups"]) == {"tempo", "vizinhos"}

    victims, severe = result["targets"]["vitima"], result["targets"]["grave"]
    assert list(victims["metrics"]) == VICTIM_ROWS
    assert list(severe["metrics"]) == SEVERE_ROWS
    for section in (victims, severe):
        assert set(section["metrics"]["modelo"]) == set(training.EVAL_SPLITS)
        assert 6_000 < section["scoring_model"]["rows"] < 12_000
        assert set(section["baseline_at_grid_edge"]) == set(section["baseline_pseudo_counts"])

    # Cada alvo é medido no próprio rótulo: o grave é mais raro.
    positives = result["splits"]["test"]["positives"]
    assert 0 < positives["grave"] < positives["vitima"]
    assert severe["train_base_rate"] < victims["train_base_rate"]

    # O modelo dedicado aprende o que o de acidente com vítima não sabe: que a
    # gravidade depende da janela.
    severe_test = {name: m["test"]["avg_precision"] for name, m in severe["metrics"].items()}
    assert severe_test["modelo"] > severe_test["modelo_vitima_reescalado"]
    assert "window" in list(severe["feature_importance"])[:3]
    # Tirar a janela derruba o modelo de gravidade; aqui o alvo com vítima não depende dela.
    assert set(victims["best_iteration"]) == {"modelo", *model.ABLATIONS}


def test_recalibration_changes_the_level_but_not_the_ranking(report):
    result, _ = report
    for section in result["targets"].values():
        raw, fixed = section["metrics"]["modelo_sem_recalibrar"], section["metrics"]["modelo"]
        assert set(section["calibrator"]) == {"predicted", "observed"}
        for split in training.EVAL_SPLITS:
            assert fixed[split]["capture_at_10"] == pytest.approx(
                raw[split]["capture_at_10"], abs=0.01
            )
            assert fixed[split]["avg_precision"] == pytest.approx(
                raw[split]["avg_precision"], rel=0.01
            )
        # No ano em que foi ajustado, o recalibrador acerta o total.
        assert fixed["valid"]["calibration"] == pytest.approx(1.0, abs=1e-6)
        assert len(section["calibration_test"]) == len(section["calibration_test_raw"]) == 10


def test_training_reports_confidence_intervals_and_paired_differences(report):
    result, _ = report
    assert result["bootstrap"] == {"replicates": 30, "cluster": "trecho", "level": 0.95}
    intervals = result["targets"]["vitima"]["intervals_test"]

    assert set(intervals) == set(VICTIM_ROWS) - {"modelo_sem_recalibrar"}
    low, high = intervals["modelo"]["capture_at_10"]
    point = result["targets"]["vitima"]["metrics"]["modelo"]["test"]["capture_at_10"]
    assert low < point < high
    # Cada alternativa traz o intervalo da diferença para o modelo.
    assert "capture_at_10_vs_modelo" in intervals["modelo_sem_tempo"]
    assert "avg_precision_vs_modelo" in intervals["historico_trecho_12m"]
    assert "capture_at_10_vs_modelo" not in intervals["modelo"]


def test_fast_training_skips_the_diagnostics_and_writes_the_same_models(splits, report, tmp_path):
    full, full_settings = report
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "load_split", lambda spark, settings, split: splits[split])
        settings = Settings(data_root=tmp_path)
        fast = training.run_training(None, settings, diagnostics=False)

    victims = fast["targets"]["vitima"]
    assert not set(victims["metrics"]) & {"modelo_linear", *model.ABLATIONS}
    assert "intervals_test" not in victims and fast["bootstrap"]["replicates"] == 0
    for target in model.TARGETS:
        name = f"{target.model_stem}.txt"
        quick = (training.models_dir(settings) / name).read_text()
        assert quick == (training.models_dir(full_settings) / name).read_text()
    assert victims["metrics"]["modelo"] == full["targets"]["vitima"]["metrics"]["modelo"]


def test_training_writes_one_scoring_model_per_target(report):
    result, settings = report
    out = training.models_dir(settings)

    for target in model.TARGETS:
        assert (out / f"{target.model_stem}.txt").exists()
        assert (out / f"{target.model_stem}_eval.txt").exists()
    saved = json.loads((out / "report.json").read_text("utf-8"))
    assert (
        saved["targets"]["grave"]["best_iteration"] == result["targets"]["grave"]["best_iteration"]
    )
    assert "modelo_sem_tempo" not in saved["targets"]["grave"]["best_iteration"]
    boosters, calibrators, version = training.load_scoring_models(settings)
    assert set(boosters) == set(calibrators) == {"risk", "risk_severe"}
    assert version == result["generated_at"]


def test_tuning_ranks_the_candidates_for_each_target(splits, tmp_path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "load_split", lambda spark, settings, split: splits[split])
        settings = Settings(data_root=tmp_path)
        result = training.run_tuning(None, settings, trials=2)

    assert set(result["targets"]) == {"vitima", "grave"}
    trials = result["targets"]["vitima"]
    assert len(trials) == 2 and trials[0]["valid_log_loss"] <= trials[1]["valid_log_loss"]
    assert result["current"] in [t["params"] for t in trials]
    assert json.loads((tmp_path / "models" / "tuning.json").read_text("utf-8")) == result


def test_mlflow_run_records_parameters_features_metrics_and_models(report, tmp_path, monkeypatch):
    import mlflow

    result, settings = report
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    run_id = training.log_to_mlflow(result, settings)

    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    assert run.data.params["num_leaves"] == str(model.LGBM_PARAMS["num_leaves"])
    # A lista de features vai inteira, como parâmetro e como arquivo.
    assert run.data.params["features"].split(",") == list(gold.FEATURES)
    assert run.data.params["n_features"] == str(len(gold.FEATURES))
    assert int(run.data.params["vitima.calibrator.knots"]) >= 2
    logged = mlflow.artifacts.load_dict(f"runs:/{run_id}/features.json")
    assert logged["features"] == list(gold.FEATURES) and "tempo" in logged["feature_groups"]
    expected = result["targets"]["grave"]["metrics"]["modelo"]["test"]["capture_at_10"]
    assert run.data.metrics["grave.test.modelo.capture_at_10"] == pytest.approx(expected)
    assert "vitima.test.modelo_sem_vizinhos.avg_precision" in run.data.metrics
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert {"features.json", "report.json"} <= artifacts
    assert (settings.data_root / "mlflow" / "mlflow.db").exists()


def cells_table(spark, splits):
    """As células de mentira no formato de gold.cells, com a partição por mês."""
    frames = []
    for split, df in splits.items():
        frames.append(df.head(300).assign(split=split, ref_month=df["date"].iloc[0]))
    return spark.createDataFrame(pd.concat(frames, ignore_index=True))


def test_load_split_reads_one_split_from_delta_in_a_stable_order(spark, splits, tmp_path):
    settings = Settings(data_root=tmp_path)
    write_table(cells_table(spark, splits), settings, "gold", "cells", partition_by=["ref_month"])

    test = training.load_split(spark, settings, "test")
    again = training.load_split(spark, settings, "test")

    assert len(test) == 300 and set(test["date"]) == {dt.date(2025, 6, 1)}
    assert list(test.columns) == [
        *gold.FEATURES,
        "y",
        "y_severe",
        "weight",
        "date",
        "sample_bucket",
    ]
    assert str(test["hist_victims_36m"].dtype) == "float32" and test["uf"].dtype == object
    pd.testing.assert_frame_equal(test, again)
    key = test[["uf", "br", "km_segment", "window"]].apply(tuple, axis=1).tolist()
    assert key == sorted(key)


def test_scoring_writes_the_forecast_for_the_next_month_and_archives_it(spark, report, tmp_path):
    result, trained = report
    settings = Settings(data_root=tmp_path)
    (tmp_path / "models").mkdir()
    for path in training.models_dir(trained).iterdir():
        (tmp_path / "models" / path.name).write_bytes(path.read_bytes())

    accidents = spark.createDataFrame(
        [
            {
                "segment_id": f"SP-116-{km:04d}",
                "uf": "SP",
                "br": 116,
                "km_segment": km,
                "occurred_date": dt.date(2025, 1 + i % 12, 10),
                "occurred_hour": 20,
                "severity": "grave" if i % 3 == 0 else "leve",
                "mortos": 0,
                "feridos_graves": 1,
                "tipo_acidente": "Colisão frontal",
                "is_urban": True,
                "tipo_pista": "Simples",
                "tracado_via": "Reta",
            }
            for i, km in enumerate([10, 10, 10, 11, 11, 12] * 4)
        ],
        "segment_id string, uf string, br int, km_segment int, occurred_date date, "
        "occurred_hour int, severity string, mortos int, feridos_graves int, "
        "tipo_acidente string, is_urban boolean, tipo_pista string, tracado_via string",
    )
    write_table(accidents, settings, "silver", "accidents")
    features = gold.build_segment_month_features(accidents)
    write_table(features, settings, "gold", "segment_month_features", partition_by=["ref_month"])

    ref_month = training.run_scoring(spark, settings)

    assert ref_month == dt.date(2026, 1, 1)  # o mês seguinte ao fim dos dados
    scores = read_table(spark, settings, "gold", "risk_scores").toPandas()
    assert len(scores) == 3 * 31 * 4  # 3 trechos, 31 dias, 4 janelas
    assert scores["risk"].between(0, 1).all() and scores["risk_severe"].between(0, 1).all()
    assert scores["risk"].nunique() > 1
    archived = read_table(spark, settings, "gold", "forecasts").toPandas()
    assert len(archived) == len(scores)
    assert set(archived["model_version"]) == {result["generated_at"]}
    assert set(archived["data_through"]) == {dt.date(2025, 12, 10)}
    # Pontuar de novo com o mesmo modelo troca a previsão, não a duplica.
    training.run_scoring(spark, settings)
    assert read_table(spark, settings, "gold", "forecasts").count() == len(scores)
