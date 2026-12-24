from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from risco_rodovias import gold, model, training
from risco_rodovias.config import Settings


def synthetic_split(seed: int, n: int, date: dt.date) -> pd.DataFrame:
    """Células de mentira: o risco cresce com o histórico e, à noite, vira grave."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({name: rng.random(n) for name in gold.FEATURES})
    df["uf"] = rng.choice(["SP", "MG", "BA"], size=n)
    df["window"] = rng.integers(0, 4, size=n)
    df["history_months"] = 36.0
    df["hist_same_window_36m"] = rng.poisson(40 * df["hist_victims_36m"])
    df["hist_severe_36m"] = rng.poisson(8 * df["hist_victims_36m"])
    df["hist_severe_same_window_36m"] = rng.poisson(2 * df["hist_victims_36m"])
    df["y"] = (rng.random(n) < 0.05 + 0.4 * df["hist_victims_36m"]).astype(int)
    df["y_severe"] = df["y"] * (rng.random(n) < np.where(df["window"] == 0, 0.8, 0.1))
    # Como em gold.cells: o treino guarda 5% dos negativos e a avaliação, 25%.
    keep_permille = 50 if date.year < 2024 else 250
    df["sample_bucket"] = rng.integers(0, keep_permille, size=n)
    df["weight"] = np.where(df["y"] == 1, 1.0, 1000 / keep_permille)
    df["date"] = date
    return df


@pytest.fixture
def report(monkeypatch, tmp_path):
    splits = {
        "train": synthetic_split(1, 6_000, dt.date(2023, 6, 1)),
        "valid": synthetic_split(2, 2_000, dt.date(2024, 6, 1)),
        "test": synthetic_split(3, 2_000, dt.date(2025, 6, 1)),
        "holdout": synthetic_split(4, 2_000, dt.date(2026, 6, 1)),
    }
    monkeypatch.setattr(training, "load_split", lambda spark, settings, split: splits[split])
    settings = Settings(data_root=tmp_path)
    return training.run_training(None, settings), settings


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


def test_training_reports_each_target_against_its_own_baselines(report):
    result, settings = report
    assert list(result["targets"]) == ["vitima", "grave"]

    victims, severe = result["targets"]["vitima"], result["targets"]["grave"]
    assert list(victims["metrics"]) == [
        "historico_trecho_12m",
        "historico_trecho_janela_12m",
        "historico_trecho_janela_36m",
        "modelo_sem_tempo",
        "modelo",
    ]
    assert list(severe["metrics"]) == [
        "historico_grave_trecho_36m",
        "historico_grave_trecho_janela_36m",
        "historico_vitima_trecho_janela_36m",
        "modelo_vitima_reescalado",
        "modelo",
    ]
    for section in (victims, severe):
        assert set(section["metrics"]["modelo"]) == set(training.EVAL_SPLITS)
        assert 6_000 < section["scoring_model"]["rows"] < 12_000

    # Cada alvo é medido no próprio rótulo: o grave é mais raro.
    positives = result["splits"]["test"]["positives"]
    assert 0 < positives["grave"] < positives["vitima"]
    rate = {
        name: s["metrics"]["modelo"]["test"]["base_rate"] for name, s in result["targets"].items()
    }
    assert rate["grave"] < rate["vitima"]
    assert severe["train_base_rate"] < victims["train_base_rate"]

    # O modelo dedicado aprende o que o de acidente com vítima não sabe: que a
    # gravidade depende da janela.
    severe_test = {name: m["test"]["avg_precision"] for name, m in severe["metrics"].items()}
    assert severe_test["modelo"] > severe_test["modelo_vitima_reescalado"]
    assert "window" in list(severe["feature_importance"])[:3]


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
