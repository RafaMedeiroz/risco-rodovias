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
    # A grade antiga parava em 3000; a nova deixa o prior pesar o quanto precisar.
    assert tuned.pseudo > 3000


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
    assert own.tuned(valid, "y_severe").pseudo == model.PSEUDO_GRID[0]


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


def test_model_never_uses_the_segment_coordinate():
    # A coordenada do trecho é a mediana de todos os boletins, inclusive futuros.
    assert not {"latitude", "longitude"} & set(gold.FEATURES)
    assert set(model.NEIGHBOUR_FEATURES) < set(gold.FEATURES)
    for name, features in model.ABLATIONS.items():
        assert set(features) < set(gold.FEATURES), name
    both = set(model.ABLATIONS["modelo_sem_tempo_nem_vizinhos"])
    assert not both & (set(model.TIME_FEATURES) | set(model.NEIGHBOUR_FEATURES))


def test_pseudo_count_grid_is_wide_enough_for_rare_events():
    assert model.PSEUDO_GRID[0] == 10 and model.PSEUDO_GRID[-1] == 1_000_000
    # Trechos com taxas parecidas entre si pedem muito "histórico imaginário":
    # com taxa média de 0,5% e pouca dispersão, o ideal teórico é 4 mil células,
    # acima do teto da grade antiga (3 mil) e longe das bordas da nova.
    rng = np.random.default_rng(3)
    n, exposure = 200_000, 1460.0
    rate = rng.gamma(shape=20, scale=0.005 / 20, size=n)
    valid = pd.DataFrame({"count": rng.poisson(rate * exposure), "weight": 1.0})
    valid["y"] = (rng.random(n) < rate).astype(int)
    baseline = model.RateBaseline("b", "count", lambda df: np.full(len(df), exposure), prior=0.005)

    tuned = baseline.tuned(valid)

    assert 3000 < tuned.pseudo < 30_000


def test_calibrator_fixes_the_level_without_changing_the_order():
    rng = np.random.default_rng(5)
    n = 400_000
    truth = np.clip(rng.lognormal(-5, 1, n), 0, 0.5)
    w = np.ones(n)
    # Modelo que ordena certo, mas superestima as células de menor risco em
    # 80% e as demais em 5%: o erro não é uma inclinação.
    distorted = np.where(truth < np.quantile(truth, 0.1), 1.8 * truth, 1.05 * truth)
    y_fit = (rng.random(n) < truth).astype(int)
    y_new = (rng.random(n) < truth).astype(int)

    calibrator = model.Calibrator.fit(y_fit, distorted, w)
    fixed = calibrator(distorted)

    before = model.calibration_table(y_new, distorted, w).iloc[0]
    after = model.calibration_table(y_new, fixed, w).iloc[0]
    assert before["predicted_rate"] / before["observed_rate"] > 1.3
    assert after["predicted_rate"] / after["observed_rate"] == pytest.approx(1.0, abs=0.15)
    assert model.evaluate(y_new, fixed, w)["calibration"] == pytest.approx(1.0, abs=0.03)
    # A ordem não muda, nem empata: as métricas de ranqueamento ficam idênticas.
    order = np.argsort(distorted)
    assert (np.diff(fixed[order]) >= 0).all()
    assert len(np.unique(fixed)) > 0.999 * len(np.unique(distorted))
    raw, new = model.evaluate(y_new, distorted, w), model.evaluate(y_new, fixed, w)
    assert new["avg_precision"] == pytest.approx(raw["avg_precision"], rel=1e-6)
    assert new["capture_at_10"] == pytest.approx(raw["capture_at_10"], abs=1e-6)
    # No conjunto em que foi ajustado, o total previsto fecha com o observado.
    assert model.evaluate(y_fit, fixed, w)["calibration"] == pytest.approx(1.0, abs=1e-6)

    again = model.Calibrator.from_dict(calibrator.to_dict())
    assert again == calibrator
    # Sem ajuste, é a identidade.
    assert model.Calibrator()(np.array([0.2, 0.001])) == pytest.approx([0.2, 0.001])


def test_linear_model_finds_the_main_effect_but_not_the_interaction():
    rng = np.random.default_rng(6)
    n = 8_000
    df = pd.DataFrame({name: rng.random(n) for name in gold.FEATURES})
    df["uf"] = rng.choice(["SP", "MG", "BA"], size=n)
    df["window"] = rng.integers(0, 4, size=n)
    df["dow"] = rng.integers(1, 8, size=n)
    df["month"] = rng.integers(1, 13, size=n)
    df["share_severe"] = np.where(rng.random(n) < 0.2, np.nan, df["share_severe"])
    df["y"] = (rng.random(n) < 0.02 + 0.3 * df["hist_victims_12m"] * (df["window"] == 3)).astype(
        int
    )
    df["weight"] = 1.0
    train, valid = df.iloc[:6_000], df.iloc[6_000:]
    y, w = valid["y"].to_numpy(), valid["weight"].to_numpy()

    linear = model.evaluate(y, model.predict_linear(model.fit_linear(train), valid), w)
    trees = model.evaluate(y, model.predict(model.fit(train, valid), valid), w)

    assert linear["skill"] > 0.02  # a janela da noite sozinha já diz algo
    assert trees["skill"] > linear["skill"]  # a interação com o histórico, só as árvores


def test_bootstrap_resamples_segments_and_pairs_the_comparison():
    rng = np.random.default_rng(8)
    n_segments, per_segment = 400, 50
    segment = np.repeat(np.arange(n_segments), per_segment)
    risk = np.repeat(rng.lognormal(-3, 1, n_segments), per_segment)
    y = (rng.random(len(risk)) < np.clip(risk, 0, 1)).astype(int)
    w = np.ones(len(y))
    predictions = {"bom": risk, "ruido": rng.random(len(risk))}

    by_segment = model.bootstrap_intervals(y, w, segment, predictions, "ruido", n_boot=100)
    by_cell = model.bootstrap_intervals(y, w, np.arange(len(y)), predictions, "ruido", n_boot=100)

    point = model.evaluate(y, risk, w)
    for metric in ("avg_precision", "capture_at_10"):
        low, high = by_segment["bom"][metric]
        assert low < point[metric] < high
    # O ganho sobre o ruído é distinguível: o intervalo da diferença não cruza o zero.
    assert by_segment["bom"]["capture_at_10_vs_ruido"][0] > 0
    assert "capture_at_10_vs_ruido" not in by_segment["ruido"]

    # As células de um trecho andam juntas: sortear células soltas estreita o intervalo.
    def width(ci):
        return ci["bom"]["capture_at_10"][1] - ci["bom"]["capture_at_10"][0]

    assert width(by_segment) > 1.5 * width(by_cell)
    # Mesma semente, mesmo intervalo.
    assert by_segment == model.bootstrap_intervals(y, w, segment, predictions, "ruido", n_boot=100)


def test_hyperparameter_search_starts_from_the_current_setting_and_ranks_by_validation():
    candidates = model.sample_candidates(4)
    assert candidates[0] == {name: model.LGBM_PARAMS[name] for name in model.SEARCH_SPACE}
    assert candidates == model.sample_candidates(4) and len(candidates) == 4
    assert all(c[name] in values for c in candidates for name, values in model.SEARCH_SPACE.items())

    rng = np.random.default_rng(9)
    n = 3_000
    df = pd.DataFrame({name: rng.random(n) for name in gold.FEATURES})
    df["uf"] = "SP"
    df["y"] = (rng.random(n) < 0.05 + 0.4 * df["hist_victims_36m"]).astype(int)
    df["weight"] = 1.0
    results = model.search(df.iloc[:2_000], df.iloc[2_000:], "y", candidates[:2])

    assert [r["valid_log_loss"] for r in results] == sorted(r["valid_log_loss"] for r in results)
    assert {tuple(r["params"].items()) for r in results} == {
        tuple(c.items()) for c in candidates[:2]
    }
    assert all(r["best_iteration"] >= 1 for r in results)


def test_spark_scoring_applies_the_calibrator(spark):
    rng = np.random.default_rng(4)
    n = 3_000
    df = pd.DataFrame({name: rng.random(n) for name in gold.FEATURES})
    df["uf"] = "SP"
    df["y"] = (rng.random(n) < 0.05 + 0.4 * df["hist_victims_36m"]).astype(int)
    df["weight"] = 1.0
    booster = model.fit(df.iloc[:2_000], df.iloc[2_000:])
    grid = df.tail(20).assign(
        segment_id=[f"SP-116-{i:04d}" for i in range(20)], date=pd.Timestamp("2026-11-01").date()
    )
    half = model.Calibrator(predicted=(0.0,), observed=(float(np.log(0.5)),))  # chance / 2

    scored = model.score(spark.createDataFrame(grid), {"risk": booster}, {"risk": half}).toPandas()

    expected = dict(zip(grid["segment_id"], half(model.predict(booster, grid)), strict=True))
    for row in scored.itertuples():
        assert row.risk == pytest.approx(expected[row.segment_id], rel=1e-5)
