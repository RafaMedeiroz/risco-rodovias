from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from risco_rodovias import gold, model
from risco_rodovias.silver import UFS


def test_weights_put_metrics_back_on_the_real_scale():
    # 1 positivo e 2 negativos amostrados, cada negativo valendo 50 células.
    y = np.array([1, 0, 0])
    w = np.array([1.0, 50.0, 50.0])
    p = np.array([0.5, 0.01, 0.01])
    m = model.evaluate(y, p, w)

    assert m["base_rate"] == pytest.approx(1 / 101)
    # Previsto: 0.5 + 100 * 0.01 = 1.5 acidentes para 1 ocorrido.
    assert m["calibration"] == pytest.approx(1.5)
    assert m["avg_precision"] == pytest.approx(1.0)
    assert m["capture_at_1"] == pytest.approx(1.0)


def test_constant_prediction_has_zero_skill_and_chance_level_precision():
    rng = np.random.default_rng(1)
    y = (rng.random(20_000) < 0.05).astype(int)
    w = np.ones_like(y, dtype=float)
    m = model.evaluate(y, np.full(len(y), y.mean()), w)

    assert m["skill"] == pytest.approx(0.0, abs=1e-9)
    assert m["avg_precision"] == pytest.approx(y.mean(), rel=1e-6)
    assert m["calibration"] == pytest.approx(1.0)
    # Todas as células empatadas: o topo 10% captura ~10%, sem viés de ordem.
    assert m["capture_at_10"] == pytest.approx(0.10, abs=0.03)


def test_ties_are_not_broken_by_row_order():
    # Positivos todos no começo do arquivo e previsão idêntica para todo mundo:
    # desempatar pela ordem daria captura de 100% no topo.
    y = np.array([1] * 100 + [0] * 9_900)
    w = np.ones(len(y))
    m = model.evaluate(y, np.full(len(y), 0.01), w)
    assert m["capture_at_5"] < 0.15


def test_calibration_table_bins_have_equal_cells_and_cover_all_accidents():
    rng = np.random.default_rng(2)
    p = rng.random(5_000) * 0.2
    y = (rng.random(5_000) < p).astype(int)
    w = np.where(y == 1, 1.0, 10.0)
    table = model.calibration_table(y, p, w, bins=5)

    assert len(table) == 5
    assert table["share_of_accidents"].sum() == pytest.approx(1.0)
    assert table["predicted_rate"].is_monotonic_increasing


def rates(victims: float, severe: float | None = None) -> dict[str, float]:
    return {"y": victims, "y_severe": victims / 4 if severe is None else severe}


def test_baseline_shrinks_towards_the_prior_and_never_predicts_zero():
    prior = 0.001
    baseline = model.baselines(model.VICTIMS, rates(prior))[1]  # trecho + janela, 12 meses
    df = pd.DataFrame({"hist_same_window_12m": [0, 0, 73]})

    p = baseline.predict(df)
    assert p[0] == p[1] > 0
    assert p[0] < prior  # zero acidentes em 365 células puxa para baixo da média
    # 73 em 365 = 0,2; com 365 pseudo-células na taxa média fica perto de 0,1.
    assert p[2] == pytest.approx((73 + 365 * prior) / 730)


def test_baseline_tuning_picks_the_pseudo_count_with_lowest_validation_loss():
    rng = np.random.default_rng(3)
    true_rate = 0.02
    counts = rng.poisson(true_rate * 365, size=4_000)
    valid = pd.DataFrame(
        {
            "hist_same_window_12m": counts,
            "y": (rng.random(4_000) < true_rate).astype(int),
            "weight": 1.0,
        }
    )
    # Todos os trechos têm a mesma taxa real: o melhor é confiar no prior.
    tuned = model.baselines(model.VICTIMS, rates(true_rate))[1].tuned(valid)
    assert tuned.pseudo == 3000


def test_severe_baselines_use_their_own_history_or_rescale_the_victim_history():
    own, _, from_victims = model.baselines(model.SEVERE, rates(0.001, severe=0.0002))
    df = pd.DataFrame(
        {"hist_severe_36m": [0, 6], "hist_same_window_36m": [0, 30], "history_months": [36, 36]}
    )
    cells = 36 * 365.25 / 12  # células por janela em 36 meses

    # Histórico do próprio evento: 6 graves em 36 meses, somando as 4 janelas.
    p_own = own.predict(df)
    assert p_own[1] == pytest.approx((6 + 365 * 0.0002) / (cells * 4 + 365))
    assert 0 < p_own[0] < 0.0002

    # Histórico de acidente com vítima, convertido pela fração que é grave (1/5).
    p_victims = from_victims.predict(df)
    assert p_victims[1] == pytest.approx((30 + 365 * 0.001) / (cells + 365) / 5)
    # Ajustar o pseudo mantém a conversão e mede o erro no rótulo certo.
    valid = df.assign(y=[1, 1], y_severe=[0, 1], weight=1.0)
    assert from_victims.tuned(valid, "y_severe").scale == pytest.approx(0.2)
    # O histórico separa os dois trechos: o melhor é confiar nele, não na média.
    assert own.tuned(valid, "y_severe").pseudo == 30


def test_prepare_features_keeps_order_and_fixed_state_categories():
    df = pd.DataFrame({name: [1, 0] for name in gold.FEATURES})
    df["uf"] = ["SP", "RR"]
    df["is_weekend"] = [True, False]
    df["share_urban"] = [None, 0.5]

    X = model.prepare_features(df)
    assert list(X.columns) == list(gold.FEATURES)
    assert list(X["uf"].cat.categories) == list(UFS)
    assert X["is_weekend"].tolist() == [1.0, 0.0]
    assert np.isnan(X["share_urban"].iloc[0])

    # Um lote com um único estado codifica igual a um lote com todos.
    only_rr = model.prepare_features(df.iloc[[1]])
    assert only_rr["uf"].cat.codes.iloc[0] == X["uf"].cat.codes.iloc[1]


def test_model_learns_a_planted_signal_and_scores_in_spark(spark):
    rng = np.random.default_rng(4)
    n = 6_000
    df = pd.DataFrame({name: rng.random(n) for name in gold.FEATURES})
    df["uf"] = rng.choice(["SP", "MG", "BA"], size=n)
    df["window"] = rng.integers(0, 4, size=n)
    # Risco depende do histórico do trecho e da janela da noite.
    rate = 0.02 + 0.3 * df["hist_victims_12m"] * (df["window"] == 3)
    df["y"] = (rng.random(n) < rate).astype(int)
    df["weight"] = 1.0
    train, valid = df.iloc[:4_000], df.iloc[4_000:]

    booster = model.fit(train, valid)
    p = model.predict(booster, valid)
    m = model.evaluate(valid["y"].to_numpy(), p, valid["weight"].to_numpy())
    assert m["skill"] > 0.05
    top = list(model.feature_importance(booster))[:2]
    assert set(top) == {"hist_victims_12m", "window"}

    # A pontuação distribuída dá o mesmo número que a local.
    grid = valid.head(50).assign(
        segment_id=[f"SP-116-{i:04d}" for i in range(50)],
        date=pd.Timestamp("2026-11-01").date(),
    )
    # Um segundo modelo, com outro rótulo, preenche outra coluna da mesma tabela.
    df["y_severe"] = df["y"] * (rng.random(n) < 0.5)
    severe = model.fit(df.iloc[:4_000], df.iloc[4_000:], label="y_severe")
    scored = model.score(
        spark.createDataFrame(grid), {"risk": booster, "risk_severe": severe}
    ).toPandas()
    expected = dict(zip(grid["segment_id"], model.predict(booster, grid), strict=True))
    expected_severe = dict(zip(grid["segment_id"], model.predict(severe, grid), strict=True))
    assert len(scored) == 50
    for row in scored.itertuples():
        assert row.risk == pytest.approx(expected[row.segment_id], rel=1e-5)
        assert row.risk_severe == pytest.approx(expected_severe[row.segment_id], rel=1e-5)
    assert scored["risk_severe"].mean() < scored["risk"].mean()
