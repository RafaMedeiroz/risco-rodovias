"""Modelo de risco: métricas, baselines, treino e pontuação.

O modelo estima a probabilidade de uma célula ``(trecho, data, janela)`` ter
acidente. São dois alvos, um modelo para cada: acidente com vítima e acidente
grave ou fatal (ver ``TARGETS``). Um modelo só vale alguma coisa se for melhor
do que o que já se faz sem modelo nenhum, então tudo aqui é medido contra
baselines de histórico: "este trecho, nesta faixa de horário, teve N acidentes
no último ano".

Todas as métricas usam o peso da linha (``weight``), que desfaz a amostragem
dos negativos. Sem ele os números descreveriam a amostra, não a estrada.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from sklearn.metrics import average_precision_score, log_loss

from risco_rodovias.gold import (
    CALENDAR_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    N_WINDOWS,
)
from risco_rodovias.silver import UFS


@dataclass(frozen=True)
class Target:
    """Um evento que se quer prever, com onde ele mora em cada tabela."""

    name: str
    description: str
    label: str  # coluna de rótulo em gold.cells
    score_col: str  # coluna de probabilidade em gold.risk_scores
    model_stem: str  # nome do arquivo do modelo, sem extensão


VICTIMS = Target("vitima", "acidente com vítima", "y", "risk", "risk_lgbm")
SEVERE = Target("grave", "acidente grave ou fatal", "y_severe", "risk_severe", "risk_lgbm_grave")
TARGETS = (VICTIMS, SEVERE)

# Features que dizem *quando*: tirá-las deixa um modelo que só sabe *onde*.
TIME_FEATURES = (
    "window",
    *CALENDAR_FEATURES,
    "hist_same_window_12m",
    "hist_same_window_36m",
    "hist_severe_same_window_36m",
)
# Features que olham os quilômetros vizinhos e a rodovia inteira.
NEIGHBOUR_FEATURES = (
    "nbr2_victims_12m",
    "nbr5_victims_12m",
    "nbr5_severe_36m",
    "road_victims_12m",
)
STATIC_FEATURES = tuple(f for f in FEATURES if f not in TIME_FEATURES)
# Ablações: o mesmo algoritmo sem um grupo de features. A diferença para o
# modelo completo é quanto aquele grupo acrescenta.
ABLATIONS: dict[str, tuple[str, ...]] = {
    "modelo_sem_tempo": STATIC_FEATURES,
    "modelo_sem_vizinhos": tuple(f for f in FEATURES if f not in NEIGHBOUR_FEATURES),
    "modelo_sem_tempo_nem_vizinhos": tuple(
        f for f in STATIC_FEATURES if f not in NEIGHBOUR_FEATURES
    ),
}

LGBM_PARAMS: dict[str, object] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "seed": 42,
    # Mesmo dado e mesma semente dão o mesmo modelo, independentemente de como
    # o LightGBM dividir o trabalho entre os núcleos.
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
MAX_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 50
TOP_FRACTIONS = (0.01, 0.05, 0.10)
# Grade do pseudo-contador dos baselines, em células: de 10 a 1 milhão, quatro
# pontos por década. A grade antiga parava em 3 mil e o baseline de acidente
# grave encostava nesse teto; nesta, nenhum baseline para na borda.
PSEUDO_GRID = tuple(float(round(10**e)) for e in np.arange(1, 6.01, 0.25))
_EPS = 1e-9


def prepare_features(df: pd.DataFrame, features: Sequence[str] = FEATURES) -> pd.DataFrame:
    """Matriz do modelo, com colunas, ordem e categorias sempre iguais.

    As categorias de UF são fixas: se viessem dos dados, um lote de pontuação
    sem acidentes em Roraima codificaria os estados de outro jeito que o treino.
    """
    out = pd.DataFrame(index=df.index)
    for name in features:
        if name in CATEGORICAL_FEATURES:
            out[name] = pd.Categorical(df[name], categories=UFS)
        else:
            out[name] = pd.to_numeric(df[name], errors="coerce").astype("float32")
    return out


def evaluate(y: np.ndarray, p: np.ndarray, w: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Métricas de uma previsão, na escala real da estrada.

    ``avg_precision``  qualidade do ranqueamento para evento raro (área sob a
                       curva precisão x cobertura). Um sorteio vale ``base_rate``.
    ``log_loss``       penaliza probabilidade errada; menor é melhor.
    ``skill``          quanto do log loss de "prever sempre a taxa média" foi
                       eliminado. 0 = não ajuda; 1 = perfeito.
    ``capture_at_X``   fração dos acidentes que cai nos X% de células de maior
                       risco. É a métrica operacional: onde pôr a viatura.
    ``calibration``    acidentes previstos / acidentes ocorridos. 1 = a soma
                       das probabilidades bate com a realidade.
    """
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    w = np.asarray(w, dtype=float)
    positives, total = float((y * w).sum()), float(w.sum())
    base_rate = positives / total

    loss = log_loss(y, p, sample_weight=w)
    base_loss = log_loss(y, np.full_like(p, base_rate), sample_weight=w)
    metrics = {
        "base_rate": base_rate,
        "avg_precision": float(average_precision_score(y, p, sample_weight=w)),
        "log_loss": float(loss),
        "skill": float(1 - loss / base_loss),
        "calibration": float((p * w).sum() / positives),
    }

    # Empates são comuns nos baselines (muitos trechos com a mesma contagem).
    # Embaralhar antes de ordenar desempata por sorteio, em vez de pela ordem
    # do arquivo, que poderia favorecer positivos ou negativos.
    shuffled = np.random.default_rng(seed).permutation(len(p))
    order = shuffled[np.argsort(-p[shuffled], kind="stable")]
    cum_cells = np.cumsum(w[order])
    cum_positives = np.cumsum((y * w)[order])
    for fraction in TOP_FRACTIONS:
        cut = min(int(np.searchsorted(cum_cells, fraction * total)), len(p) - 1)
        metrics[f"capture_at_{round(fraction * 100)}"] = float(cum_positives[cut] / positives)
    return metrics


def calibration_table(y: np.ndarray, p: np.ndarray, w: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Previsto x observado por faixa de risco, cada faixa com o mesmo nº de células."""
    order = np.argsort(p)
    y, p, w = np.asarray(y)[order], np.asarray(p)[order], np.asarray(w)[order]
    edges = np.searchsorted(np.cumsum(w), np.linspace(0, w.sum(), bins + 1)[1:-1])
    rows = []
    for i, idx in enumerate(np.split(np.arange(len(p)), edges)):
        cells = w[idx].sum()
        rows.append(
            {
                "bin": i + 1,
                "predicted_rate": float((p[idx] * w[idx]).sum() / cells),
                "observed_rate": float((y[idx] * w[idx]).sum() / cells),
                "share_of_accidents": float((y[idx] * w[idx]).sum() / (y * w).sum()),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class RateBaseline:
    """Taxa histórica do trecho, puxada para a média quando há pouco histórico.

    ``p = scale * (acidentes + pseudo * prior) / (células observadas + pseudo)``

    ``pseudo`` é quanto "histórico imaginário" na taxa média se soma ao trecho:
    sem isso, um trecho com zero acidentes em 12 meses teria risco exatamente
    zero. O valor é escolhido na validação, como os hiperparâmetros do modelo,
    para a comparação ser justa.

    ``scale`` serve para prever um evento a partir do histórico de outro mais
    frequente: a taxa de acidente com vítima vezes a fração deles que é grave.
    """

    name: str
    count_col: str
    exposure: Callable[[pd.DataFrame], np.ndarray]
    prior: float
    pseudo: float = 365.0
    scale: float = 1.0

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        counts = df[self.count_col].to_numpy(dtype=float)
        rate = (counts + self.pseudo * self.prior) / (self.exposure(df) + self.pseudo)
        return self.scale * rate

    def tuned(
        self,
        valid: pd.DataFrame,
        label: str = "y",
        grid: Sequence[float] = PSEUDO_GRID,
    ) -> RateBaseline:
        y, w = valid[label].to_numpy(), valid["weight"].to_numpy()

        def loss(pseudo: float) -> float:
            p = replace(self, pseudo=pseudo).predict(valid)
            return log_loss(y, np.clip(p, _EPS, 1 - _EPS), sample_weight=w)

        return replace(self, pseudo=min(grid, key=loss))


def _cells_36m(df: pd.DataFrame) -> np.ndarray:
    """Células por janela nos últimos 36 meses (menos, nos primeiros anos)."""
    months = np.minimum(df["history_months"].to_numpy(dtype=float), 36)
    return months * 365.25 / 12


def _all_windows(exposure: Callable[[pd.DataFrame], np.ndarray]):
    return lambda df: exposure(df) * N_WINDOWS


def _constant(cells: float) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda df: np.full(len(df), cells)


def baselines(target: Target, rates: Mapping[str, float]) -> list[RateBaseline]:
    """Baselines de um alvo. ``rates`` é a taxa de cada rótulo no treino."""
    victims = rates[VICTIMS.label]
    if target == VICTIMS:
        return [
            # Onde: o trecho, sem olhar a hora. É o mapa de pontos críticos.
            RateBaseline(
                "historico_trecho_12m", "hist_victims_12m", _constant(365 * N_WINDOWS), victims
            ),
            # Onde e quando: o trecho naquela faixa de horário.
            RateBaseline(
                "historico_trecho_janela_12m", "hist_same_window_12m", _constant(365), victims
            ),
            RateBaseline(
                "historico_trecho_janela_36m", "hist_same_window_36m", _cells_36m, victims
            ),
        ]
    if target == SEVERE:
        severe = rates[SEVERE.label]
        return [
            # O histórico do próprio evento: acidentes graves do trecho.
            RateBaseline(
                "historico_grave_trecho_36m", "hist_severe_36m", _all_windows(_cells_36m), severe
            ),
            RateBaseline(
                "historico_grave_trecho_janela_36m",
                "hist_severe_same_window_36m",
                _cells_36m,
                severe,
            ),
            # O histórico de qualquer acidente com vítima, que tem mais volume,
            # convertido pela fração média de acidentes que são graves.
            RateBaseline(
                "historico_vitima_trecho_janela_36m",
                "hist_same_window_36m",
                _cells_36m,
                victims,
                scale=severe / victims,
            ),
        ]
    raise ValueError(f"alvo sem baselines: {target.name}")


# --------------------------------------------------------------- calibração


_MIN_CALIBRATION_SLOPE = 0.05
_CALIBRATION_BINS = 20


@dataclass(frozen=True)
class Calibrator:
    """Recalibração monótona da probabilidade, ajustada em um ano que o modelo não viu.

    O modelo ordena bem as células, mas erra o nível nas pontas: superestima em
    dezenas de por cento as de risco mais baixo. Nenhuma curva de dois ou três
    parâmetros conserta isso (o erro não é uma inclinação), então o recalibrador
    é uma linha quebrada: as células de validação são divididas em faixas de
    risco, e cada faixa liga o risco médio previsto à taxa observada nela.
    Entre as faixas a ligação é linear no logit; além das pontas, segue
    paralela à identidade.

    A linha é estritamente crescente, então a ordem das células não muda:
    captura e precisão média ficam idênticas, só a probabilidade é corrigida.
    """

    predicted: tuple[float, ...] = (0.0,)  # logit do risco previsto em cada faixa
    observed: tuple[float, ...] = (0.0,)  # logit da taxa observada na faixa

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
        z = np.log(p / (1 - p))
        x, y = np.asarray(self.predicted), np.asarray(self.observed)
        fixed = np.interp(z, x, y)
        fixed = np.where(z < x[0], y[0] + (z - x[0]), fixed)
        fixed = np.where(z > x[-1], y[-1] + (z - x[-1]), fixed)
        return 1 / (1 + np.exp(-fixed))

    @classmethod
    def fit(
        cls, y: np.ndarray, p: np.ndarray, w: np.ndarray, bins: int = _CALIBRATION_BINS
    ) -> Calibrator:
        from sklearn.isotonic import IsotonicRegression

        p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
        order = np.argsort(p, kind="stable")
        p = p[order]
        y, w = np.asarray(y, dtype=float)[order], np.asarray(w, dtype=float)[order]
        # Dois jogos de cortes: faixas com o mesmo número de células, que dão
        # resolução onde o risco é baixo, e faixas com o mesmo número de
        # acidentes previstos, que dão resolução no topo, onde 5% das células
        # concentram metade dos acidentes e uma faixa só misturaria riscos
        # dez vezes diferentes.
        cells_cum, mass_cum = np.cumsum(w), np.cumsum(p * w)
        cuts = np.concatenate(
            [
                np.searchsorted(cells_cum, np.linspace(0, cells_cum[-1], bins // 2 + 1)[1:-1]),
                np.searchsorted(mass_cum, np.linspace(0, mass_cum[-1], bins + 1)[1:-1]),
            ]
        )
        groups = [g for g in np.split(np.arange(len(p)), np.unique(cuts)) if len(g)]
        cells = np.array([w[g].sum() for g in groups])
        mean_p = np.array([(p[g] * w[g]).sum() for g in groups]) / cells
        events = np.array([(y[g] * w[g]).sum() for g in groups])
        # Faixa sem nenhum acidente conta como meio: taxa zero não tem logit.
        rate = np.where(events > 0, events, 0.5) / np.maximum(cells, 1.0)
        # Faixas vizinhas fora de ordem (ruído) são fundidas pela regressão isotônica.
        rate = IsotonicRegression().fit(mean_p, rate, sample_weight=cells).predict(mean_p)
        predicted = np.log(mean_p / (1 - mean_p))
        observed = np.log(rate / (1 - rate))
        keep = np.concatenate([[True], np.diff(predicted) > 1e-9])
        predicted, observed = predicted[keep], observed[keep]
        # Onde a regressão isotônica fundiu faixas a linha ficaria plana e as
        # células empatariam. Uma inclinação mínima mantém a ordem do modelo.
        for i in range(1, len(observed)):
            floor = observed[i - 1] + _MIN_CALIBRATION_SLOPE * (predicted[i] - predicted[i - 1])
            observed[i] = max(observed[i], floor)
        # A linha passa pelo centro de cada faixa, mas dentro da faixa o risco
        # varia e a média não fecha exatamente. Um deslocamento único no logit
        # faz o total previsto bater com o total observado no ano de ajuste.
        total = float((y * w).sum())
        shift = 0.0
        for _ in range(30):
            fitted = cls(tuple(predicted), tuple(observed + shift))(p)
            shift += float(np.log(total / (fitted * w).sum()))
        observed = observed + shift
        return cls(tuple(float(v) for v in predicted), tuple(float(v) for v in observed))

    def to_dict(self) -> dict[str, list[float]]:
        return {"predicted": list(self.predicted), "observed": list(self.observed)}

    @classmethod
    def from_dict(cls, values: Mapping[str, Sequence[float]]) -> Calibrator:
        return cls(tuple(values["predicted"]), tuple(values["observed"]))


def fit(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: Sequence[str] = FEATURES,
    label: str = "y",
    params: Mapping[str, Any] | None = None,
) -> lgb.Booster:
    """Treina no passado e para quando a validação (o ano seguinte) deixa de melhorar."""
    dtrain = lgb.Dataset(
        prepare_features(train, features), label=train[label], weight=train["weight"]
    )
    dvalid = dtrain.create_valid(
        prepare_features(valid, features), label=valid[label], weight=valid["weight"]
    )
    return lgb.train(
        dict(params or LGBM_PARAMS),
        dtrain,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def refit(
    data: pd.DataFrame,
    rounds: int,
    features: Sequence[str] = FEATURES,
    label: str = "y",
    params: Mapping[str, Any] | None = None,
) -> lgb.Booster:
    """Treina com um número fixo de árvores, sem validação.

    Serve para o modelo final: depois que a validação escolheu quantas árvores
    usar, treina-se de novo com todos os dados, incluindo os anos que estavam
    reservados para avaliar.
    """
    dataset = lgb.Dataset(
        prepare_features(data, features), label=data[label], weight=data["weight"]
    )
    return lgb.train(dict(params or LGBM_PARAMS), dataset, num_boost_round=rounds)


def predict(booster: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(booster.predict(prepare_features(df, booster.feature_name())))


def feature_importance(booster: lgb.Booster) -> dict[str, float]:
    """Participação de cada feature no ganho total das árvores (soma 1)."""
    gain = booster.feature_importance(importance_type="gain")
    share = gain / gain.sum()
    ranked = sorted(zip(booster.feature_name(), share, strict=True), key=lambda kv: -kv[1])
    return {name: float(value) for name, value in ranked}


def score(
    grid: DataFrame,
    boosters: Mapping[str, lgb.Booster],
    calibrators: Mapping[str, Calibrator] | None = None,
) -> DataFrame:
    """Pontua uma grade no Spark, em lotes, sem trazer os dados para o driver.

    ``boosters`` leva o nome da coluna de saída ao modelo que a preenche;
    ``calibrators``, ao recalibrador aplicado em seguida, se houver.
    """
    model_texts = {col: booster.model_to_string() for col, booster in boosters.items()}
    calibrators = dict(calibrators or {})

    def predict_batches(batches: Iterable[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        local = {col: lgb.Booster(model_str=text) for col, text in model_texts.items()}
        for batch in batches:
            out = batch[["segment_id", "date", "window"]].copy()
            for col, booster in local.items():
                raw = predict(booster, batch)
                out[col] = calibrators[col](raw) if col in calibrators else raw
            yield out

    score_cols = ", ".join(f"{col} double" for col in boosters)
    return grid.mapInPandas(
        predict_batches, schema=f"segment_id string, date date, window int, {score_cols}"
    )


# ------------------------------------------------------------ modelo linear


def _linear_design(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Matriz do modelo linear: contagens em log, categorias em indicadoras."""
    out: dict[str, np.ndarray] = {}
    for name in features:
        if name in CATEGORICAL_FEATURES:
            codes = pd.Categorical(df[name], categories=UFS).codes
            for i, uf in enumerate(UFS):
                out[f"{name}={uf}"] = (codes == i).astype("float32")
        elif name in ("window", "dow", "month"):
            values = df[name].to_numpy()
            levels = {"window": range(N_WINDOWS), "dow": range(1, 8), "month": range(1, 13)}[name]
            for level in levels:
                out[f"{name}={level}"] = (values == level).astype("float32")
        else:
            values = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype="float32")
            missing = np.isnan(values)
            # Proporções (share_*) já estão entre 0 e 1; o resto é contagem.
            filled = np.where(missing, 0, values)
            out[name] = filled if name.startswith("share_") else np.log1p(np.maximum(filled, 0))
            if name.startswith("share_") or name == "months_since_last":
                out[f"{name}_ausente"] = missing.astype("float32")
    return pd.DataFrame(out, index=df.index)


def fit_linear(train: pd.DataFrame, features: Sequence[str] = FEATURES, label: str = "y"):
    """Regressão logística com as mesmas features: o que se ganha sem árvore nenhuma."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))
    pipeline.fit(
        _linear_design(train, features),
        train[label].to_numpy(),
        logisticregression__sample_weight=train["weight"].to_numpy(),
    )
    pipeline.features_ = tuple(features)
    return pipeline


def predict_linear(pipeline, df: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(_linear_design(df, pipeline.features_))[:, 1]


# --------------------------------------------------- busca de hiperparâmetros

SEARCH_SPACE: dict[str, tuple[float, ...]] = {
    "num_leaves": (15, 31, 63, 127, 255),
    "min_child_samples": (20, 100, 300, 1000),
    "feature_fraction": (0.5, 0.65, 0.8, 1.0),
    "bagging_fraction": (0.6, 0.8, 1.0),
    "lambda_l2": (0.0, 1.0, 10.0, 100.0),
}


def sample_candidates(n: int, seed: int = 42) -> list[dict[str, Any]]:
    """``n`` configurações: a atual primeiro, as demais sorteadas de ``SEARCH_SPACE``."""
    rng = np.random.default_rng(seed)
    current: dict[str, Any] = {name: LGBM_PARAMS[name] for name in SEARCH_SPACE}
    candidates = [current]
    while len(candidates) < n:
        drawn: dict[str, Any] = {
            name: values[rng.integers(len(values))] for name, values in SEARCH_SPACE.items()
        }
        if drawn not in candidates:
            candidates.append(drawn)
    return candidates


def search(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    label: str,
    candidates: Sequence[Mapping[str, Any]],
    features: Sequence[str] = FEATURES,
) -> list[dict[str, Any]]:
    """Treina cada configuração e devolve as métricas de validação, da melhor para a pior.

    O critério é o log loss da validação, o mesmo que decide a parada do treino.
    """
    y, w = valid[label].to_numpy(), valid["weight"].to_numpy()
    results = []
    for candidate in candidates:
        booster = fit(train, valid, features, label, params={**LGBM_PARAMS, **candidate})
        metrics = evaluate(y, predict(booster, valid), w)
        results.append(
            {
                "params": dict(candidate),
                "best_iteration": booster.best_iteration,
                "valid_log_loss": metrics["log_loss"],
                "valid_avg_precision": metrics["avg_precision"],
                "valid_capture_at_10": metrics["capture_at_10"],
            }
        )
    return sorted(results, key=lambda r: r["valid_log_loss"])


# ------------------------------------------------------ intervalo de confiança

_CI_METRICS = ("avg_precision", *(f"capture_at_{round(f * 100)}" for f in TOP_FRACTIONS))


def _rank(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Ordem decrescente de risco, com empates sorteados (como em ``evaluate``)."""
    shuffled = np.random.default_rng(seed).permutation(len(p))
    return shuffled[np.argsort(-p[shuffled], kind="stable")]


def bootstrap_intervals(
    y: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    reference: str | None = None,
    n_boot: int = 200,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, dict[str, list[float]]]:
    """Intervalos de confiança por bootstrap de **trechos**, não de células.

    As células de um mesmo trecho se parecem (o km perigoso é perigoso o ano
    todo), então sortear células soltas daria intervalos estreitos demais.
    Cada réplica sorteia quantas vezes cada trecho entra (Poisson de média 1)
    e recalcula as métricas com esses pesos. A ordem das células por risco não
    muda entre réplicas, então cada uma custa só duas somas acumuladas.

    Com ``reference``, devolve também o intervalo da **diferença** de cada
    previsão para a de referência, na mesma réplica (pareado): é o que diz se
    um ganho é distinguível do ruído.

    A precisão média aqui trata empates por sorteio, e não por limiar como o
    scikit-learn; para o modelo, que quase não empata, dá no mesmo.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    codes, uniques = pd.factorize(clusters)
    multiplicity = np.random.default_rng(seed).poisson(1.0, size=(n_boot, len(uniques)))

    replicates: dict[str, np.ndarray] = {}
    for name, p in predictions.items():
        order = _rank(np.asarray(p, dtype=float))
        w_sorted, codes_sorted = w[order], codes[order]
        positive_at = np.flatnonzero(y[order] > 0)
        values = np.empty((n_boot, len(_CI_METRICS)))
        for b in range(n_boot):
            weight = w_sorted * multiplicity[b, codes_sorted]
            cum_cells = np.cumsum(weight)
            positive_weight = weight[positive_at]
            cum_positives = np.cumsum(positive_weight)
            positives = cum_positives[-1]
            with np.errstate(invalid="ignore", divide="ignore"):
                precision = np.nan_to_num(cum_positives / cum_cells[positive_at])
            values[b, 0] = (precision * positive_weight).sum() / positives
            for k, fraction in enumerate(TOP_FRACTIONS, start=1):
                cut = np.searchsorted(cum_cells, fraction * cum_cells[-1])
                inside = np.searchsorted(positive_at, cut, side="right")
                values[b, k] = cum_positives[inside - 1] / positives if inside else 0.0
        replicates[name] = values

    tail = (1 - level) / 2
    out: dict[str, dict[str, list[float]]] = {}
    for name, values in replicates.items():
        low, high = np.quantile(values, [tail, 1 - tail], axis=0)
        out[name] = {m: [float(low[i]), float(high[i])] for i, m in enumerate(_CI_METRICS)}
        if reference is not None and name != reference:
            delta = values - replicates[reference]
            low, high = np.quantile(delta, [tail, 1 - tail], axis=0)
            for i, metric in enumerate(_CI_METRICS):
                out[name][f"{metric}_vs_{reference}"] = [float(low[i]), float(high[i])]
    return out
