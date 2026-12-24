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

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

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
STATIC_FEATURES = tuple(f for f in FEATURES if f not in TIME_FEATURES)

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
        grid: Sequence[float] = (30, 100, 365, 1000, 3000),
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


def fit(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: Sequence[str] = FEATURES,
    label: str = "y",
) -> lgb.Booster:
    """Treina no passado e para quando a validação (o ano seguinte) deixa de melhorar."""
    dtrain = lgb.Dataset(
        prepare_features(train, features), label=train[label], weight=train["weight"]
    )
    dvalid = dtrain.create_valid(
        prepare_features(valid, features), label=valid[label], weight=valid["weight"]
    )
    return lgb.train(
        LGBM_PARAMS,
        dtrain,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def refit(
    data: pd.DataFrame, rounds: int, features: Sequence[str] = FEATURES, label: str = "y"
) -> lgb.Booster:
    """Treina com um número fixo de árvores, sem validação.

    Serve para o modelo final: depois que a validação escolheu quantas árvores
    usar, treina-se de novo com todos os dados, incluindo os anos que estavam
    reservados para avaliar.
    """
    dataset = lgb.Dataset(
        prepare_features(data, features), label=data[label], weight=data["weight"]
    )
    return lgb.train(LGBM_PARAMS, dataset, num_boost_round=rounds)


def predict(booster: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    return booster.predict(prepare_features(df, booster.feature_name()))


def feature_importance(booster: lgb.Booster) -> dict[str, float]:
    """Participação de cada feature no ganho total das árvores (soma 1)."""
    gain = booster.feature_importance(importance_type="gain")
    share = gain / gain.sum()
    ranked = sorted(zip(booster.feature_name(), share, strict=True), key=lambda kv: -kv[1])
    return {name: float(value) for name, value in ranked}


def score(grid: DataFrame, boosters: Mapping[str, lgb.Booster]) -> DataFrame:
    """Pontua uma grade no Spark, em lotes, sem trazer os dados para o driver.

    ``boosters`` leva o nome da coluna de saída ao modelo que a preenche.
    """
    model_texts = {col: booster.model_to_string() for col, booster in boosters.items()}

    def predict_batches(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        local = {col: lgb.Booster(model_str=text) for col, text in model_texts.items()}
        for batch in batches:
            out = batch[["segment_id", "date", "window"]].copy()
            for col, booster in local.items():
                out[col] = booster.predict(prepare_features(batch, booster.feature_name()))
            yield out

    score_cols = ", ".join(f"{col} double" for col in boosters)
    return grid.mapInPandas(
        predict_batches, schema=f"segment_id string, date date, window int, {score_cols}"
    )
