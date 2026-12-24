"""Etapas de treino e pontuação: ligam as tabelas gold ao modelo.

``run_training`` treina um modelo por alvo, compara cada um com os baselines,
                 com um modelo linear e com as ablações, e grava modelos e
                 relatório.
``run_tuning``   busca de hiperparâmetros, fora do pipeline do dia a dia.
``run_scoring``  pontua o mês seguinte ao fim dos dados, que é a previsão, e
                 a arquiva para a conferência prospectiva.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from risco_rodovias import gold, model, prospective
from risco_rodovias.config import Settings
from risco_rodovias.spark import one_row, read_table, write_table

EVAL_SPLITS = ("valid", "test", "holdout")
_LABEL_COLUMNS = ("y", "y_severe", "weight", "date", "sample_bucket")
# O modelo linear treina com todos os positivos e um quinto dos negativos do
# treino: é o bastante para uma regressão logística e cabe na memória em
# precisão dupla.
_LINEAR_NEGATIVE_FRACTION = 0.2
# A busca de hiperparâmetros compara configurações entre si, não precisa do
# número exato: metade dos negativos do treino e um quinto dos da validação
# dão a mesma ordem em um terço do tempo.
_SEARCH_NEGATIVE_FRACTIONS = {"train": 0.5, "valid": 0.2}


def models_dir(settings: Settings) -> Path:
    return settings.data_root / "models"


def load_split(spark: SparkSession | None, settings: Settings, split: str) -> pd.DataFrame:
    if spark is None:
        raise ValueError("load_split precisa de uma sessão Spark.")
    cells = read_table(spark, settings, "gold", "cells").where(F.col("split") == split)
    # float de 32 bits já no Spark: a tabela chega ao pandas com metade do tamanho.
    features = [
        F.col(name) if name in gold.CATEGORICAL_FEATURES else F.col(name).cast("float").alias(name)
        for name in gold.FEATURES
    ]
    table = cells.select(*features, *_LABEL_COLUMNS).toPandas()
    # O Spark não garante a ordem das linhas, e o treino depende dela (a
    # subamostragem de cada árvore é feita por posição). Ordenar pela chave da
    # célula faz a mesma tabela produzir sempre o mesmo modelo.
    cell_key = ["date", "uf", "br", "km_segment", "window"]
    return table.sort_values(cell_key, kind="stable", ignore_index=True)


# Previsão de um modelo ou baseline para cada período de avaliação.
Predictions = dict[str, np.ndarray]


def _predict_splits(
    data: Mapping[str, pd.DataFrame], predict: Callable[[pd.DataFrame], np.ndarray]
) -> Predictions:
    return {split: predict(data[split]) for split in EVAL_SPLITS}


def segment_keys(df: pd.DataFrame) -> np.ndarray:
    """Um inteiro por trecho: é o agrupamento do bootstrap."""
    uf = pd.Categorical(df["uf"]).codes.astype(np.int64)
    br = df["br"].to_numpy(dtype=np.int64)
    km = df["km_segment"].to_numpy(dtype=np.int64)
    return (uf * 1000 + br) * 10_000 + km


def thin_negatives(df: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Todos os positivos e uma fração dos negativos, com o peso corrigido.

    Os negativos mantidos são os de hash mais baixo, então a amostra menor é um
    subconjunto exato da maior e o resultado não depende de sorteio.
    """
    negative_weight = float(df.loc[df["y"] == 0, "weight"].iloc[0])
    buckets = round(gold.SAMPLE_BUCKETS / negative_weight)
    keep = max(1, round(buckets * fraction))
    sample = df[(df["y"] == 1) | (df["sample_bucket"] < keep)].copy()
    sample.loc[sample["y"] == 0, "weight"] = negative_weight * buckets / keep
    return sample


def linear_sample(train: pd.DataFrame) -> pd.DataFrame:
    """Amostra do modelo linear: todos os positivos e um quinto dos negativos do treino."""
    return thin_negatives(train, _LINEAR_NEGATIVE_FRACTION)


def _train_target(
    data: Mapping[str, pd.DataFrame],
    target: model.Target,
    rates: Mapping[str, float],
    references: Mapping[str, Predictions],
    ablations: Mapping[str, Sequence[str]],
    linear: bool,
    n_boot: int,
) -> tuple[dict, lgb.Booster, model.Calibrator, Predictions]:
    """Treina e avalia um alvo.

    Devolve a seção dele no relatório, o modelo, o recalibrador e as previsões
    recalibradas, que servem de referência para o alvo seguinte.
    """
    train, valid, test = data["train"], data["valid"], data["test"]

    def metrics_for(predictions: Predictions) -> dict[str, dict[str, float]]:
        return {
            split: model.evaluate(
                data[split][target.label].to_numpy(),
                predictions[split],
                data[split]["weight"].to_numpy(),
            )
            for split in EVAL_SPLITS
        }

    predictions: dict[str, Predictions] = {}
    tuned = [b.tuned(valid, target.label) for b in model.baselines(target, rates)]
    for baseline in tuned:
        predictions[baseline.name] = _predict_splits(data, baseline.predict)
    predictions.update(references)

    best_iteration: dict[str, int] = {}
    if linear:
        # As mesmas features, sem árvore: quanto do resultado é o algoritmo.
        pipeline = model.fit_linear(linear_sample(train), gold.FEATURES, target.label)
        predictions["modelo_linear"] = _predict_splits(
            data, lambda df: model.predict_linear(pipeline, df)
        )
    for name, features in ablations.items():
        # Mesmo algoritmo, sem um grupo de features: separa o que o modelo
        # ganha por saber *quando* do que ganha por olhar os km vizinhos.
        ablated = model.fit(train, valid, features, target.label)
        predictions[name] = {s: model.predict(ablated, data[s]) for s in EVAL_SPLITS}
        best_iteration[name] = ablated.best_iteration

    booster = model.fit(train, valid, gold.FEATURES, target.label)
    raw = _predict_splits(data, lambda df: model.predict(booster, df))
    best_iteration["modelo"] = booster.best_iteration
    # O recalibrador é ajustado no ano de validação, que as árvores não viram,
    # e aplicado aos anos seguintes. Não muda a ordem das células.
    calibrator = model.Calibrator.fit(
        valid[target.label].to_numpy(), raw["valid"], valid["weight"].to_numpy()
    )
    predictions["modelo_sem_recalibrar"] = raw
    predictions["modelo"] = {split: calibrator(p) for split, p in raw.items()}

    y, w = test[target.label].to_numpy(), test["weight"].to_numpy()
    section = {
        "description": f"{target.description} na célula (trecho, data, janela de 6h)",
        "train_base_rate": rates[target.label],
        "baseline_pseudo_counts": {b.name: b.pseudo for b in tuned},
        "baseline_at_grid_edge": {
            b.name: b.pseudo in (model.PSEUDO_GRID[0], model.PSEUDO_GRID[-1]) for b in tuned
        },
        "best_iteration": best_iteration,
        "calibrator": calibrator.to_dict(),
        "metrics": {name: metrics_for(p) for name, p in predictions.items()},
        "feature_importance": model.feature_importance(booster),
        "calibration_test": model.calibration_table(y, predictions["modelo"]["test"], w).to_dict(
            orient="records"
        ),
        "calibration_test_raw": model.calibration_table(y, raw["test"], w).to_dict(
            orient="records"
        ),
    }
    if n_boot:
        # Intervalos de 95% no ano de teste e, para cada alternativa, o
        # intervalo da diferença para o modelo (alternativa - modelo).
        compared = {k: p["test"] for k, p in predictions.items() if k != "modelo_sem_recalibrar"}
        section["intervals_test"] = model.bootstrap_intervals(
            y, w, segment_keys(test), compared, reference="modelo", n_boot=n_boot
        )
    return section, booster, calibrator, predictions["modelo"]


def scoring_sample(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Dados do modelo final: todos os anos, na taxa de amostragem do treino.

    Os períodos de avaliação guardam 5 vezes mais células sem acidente que o
    treino, para as métricas terem menos ruído. O modelo final não precisa
    disso: fica com a fatia delas que teria sido sorteada se o período fosse de
    treino (mesmo hash, mesmo corte), e todos os anos entram com o mesmo peso.
    """
    train = data["train"]
    negative_weight = float(train.loc[train["y"] == 0, "weight"].iloc[0])
    keep_below = round(gold.SAMPLE_BUCKETS / negative_weight)
    parts = [train]
    for split in EVAL_SPLITS:
        df = data[split]
        part = df[(df["y"] == 1) | (df["sample_bucket"] < keep_below)].copy()
        part.loc[part["y"] == 0, "weight"] = negative_weight
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def run_training(
    spark: SparkSession | None, settings: Settings, diagnostics: bool = True, n_boot: int = 200
) -> dict:
    """Treina, avalia e grava os dois modelos.

    ``diagnostics=False`` pula o que só serve para entender o modelo (ablações,
    modelo linear e intervalos de confiança) e treina em menos da metade do
    tempo. Os modelos gravados são os mesmos.
    """
    data = {split: load_split(spark, settings, split) for split in ("train", *EVAL_SPLITS)}
    train = data["train"]
    rates = {
        target.label: float((train[target.label] * train["weight"]).sum() / train["weight"].sum())
        for target in model.TARGETS
    }

    report: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "splits": {
            split: {
                "from": str(df["date"].min()),
                "to": str(df["date"].max()),
                "rows": int(len(df)),
                "cells": float(df["weight"].sum()),
                "positives": {t.name: int(df[t.label].sum()) for t in model.TARGETS},
            }
            for split, df in data.items()
        },
        "params": model.LGBM_PARAMS,
        "features": list(gold.FEATURES),
        "categorical_features": list(gold.CATEGORICAL_FEATURES),
        "feature_groups": {
            "tempo": list(model.TIME_FEATURES),
            "vizinhos": list(model.NEIGHBOUR_FEATURES),
        },
        "bootstrap": {
            "replicates": n_boot if diagnostics else 0,
            "cluster": "trecho",
            "level": 0.95,
        },
        "targets": {},
    }
    boot = n_boot if diagnostics else 0

    victims, victims_booster, _, victims_predictions = _train_target(
        data,
        model.VICTIMS,
        rates,
        references={},
        ablations=model.ABLATIONS if diagnostics else {},
        linear=diagnostics,
        n_boot=boot,
    )
    # O modelo de acidente com vítima, convertido pela fração média de acidentes
    # que são graves, é a referência mais dura para o segundo alvo: mostra se
    # um modelo dedicado sabe algo sobre *gravidade* além de saber onde e
    # quando há mais acidentes.
    severe_share = rates[model.SEVERE.label] / rates[model.VICTIMS.label]
    rescaled = {split: p * severe_share for split, p in victims_predictions.items()}
    severe, severe_booster, _, _ = _train_target(
        data,
        model.SEVERE,
        rates,
        references={"modelo_vitima_reescalado": rescaled},
        ablations={},
        linear=diagnostics,
        n_boot=boot,
    )
    report["targets"] = {model.VICTIMS.name: victims, model.SEVERE.name: severe}
    evaluated = {model.VICTIMS: victims_booster, model.SEVERE: severe_booster}

    # As métricas acima são dos modelos que nunca viram 2024 em diante. Os
    # modelos que vão pontuar o futuro são outros: mesmo algoritmo e mesmo
    # número de árvores, treinados com todos os anos, para não desperdiçar os
    # mais recentes. Por construção eles não têm avaliação própria; quem os
    # avalia é a conferência prospectiva. O recalibrador é o do modelo de
    # avaliação: a forma do erro (superestimar as células de menor risco) vem
    # do algoritmo e se repete, mas o nível pode diferir.
    everything = scoring_sample(data)
    out = models_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    for target, booster in evaluated.items():
        rounds = booster.best_iteration
        final = model.refit(everything, rounds, label=target.label)
        report["targets"][target.name]["scoring_model"] = {
            "trained_through": str(everything["date"].max()),
            "rows": int(len(everything)),
            "cells": float(everything["weight"].sum()),
            "rounds": rounds,
        }
        booster.save_model(str(out / f"{target.model_stem}_eval.txt"), num_iteration=rounds)
        final.save_model(str(out / f"{target.model_stem}.txt"))
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return report


def run_tuning(
    spark: SparkSession | None, settings: Settings, trials: int = 8, seed: int = 42
) -> dict:
    """Busca aleatória de hiperparâmetros, julgada no ano de validação.

    Não faz parte do ``risco run``: a configuração escolhida fica escrita em
    ``model.LGBM_PARAMS``, versionada, e o pipeline continua determinístico. O
    resultado da busca vai para ``<data>/models/tuning.json``.
    """
    train = thin_negatives(
        load_split(spark, settings, "train"), _SEARCH_NEGATIVE_FRACTIONS["train"]
    )
    valid = thin_negatives(
        load_split(spark, settings, "valid"), _SEARCH_NEGATIVE_FRACTIONS["valid"]
    )
    candidates = model.sample_candidates(trials, seed)
    result: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "criterion": "log loss na validação",
        "negative_fractions": _SEARCH_NEGATIVE_FRACTIONS,
        "rows": {"train": int(len(train)), "valid": int(len(valid))},
        "space": {name: list(values) for name, values in model.SEARCH_SPACE.items()},
        "current": candidates[0],
        "targets": {},
    }
    for target in model.TARGETS:
        result["targets"][target.name] = model.search(train, valid, target.label, candidates)
    out = models_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tuning.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    return result


def log_to_mlflow(report: dict, settings: Settings) -> str:
    """Registra a rodada no MLflow e devolve o id dela.

    Usa um banco SQLite dentro de ``data/``, que ``mlflow ui`` sabe abrir. Se
    ``MLFLOW_TRACKING_URI`` estiver definida, registra lá.
    """
    import logging
    import os

    # Dica que o MLflow imprime ao ser importado dentro de assistentes de código.
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    # Ao gravar o modelo, o MLflow narra como descobriu as dependências do
    # ambiente e avisa que não achou a versão do pip (o uv não o instala).
    # Nada disso pede ação; erros de verdade continuam aparecendo.
    for noisy in ("mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    if not os.getenv("MLFLOW_TRACKING_URI"):
        store = settings.data_root / "mlflow"
        store.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
        if mlflow.get_experiment_by_name("risco-rodovias") is None:
            mlflow.create_experiment(
                "risco-rodovias", artifact_location=(store / "artifacts").as_uri()
            )
    mlflow.set_experiment("risco-rodovias")

    out = models_dir(settings)
    with mlflow.start_run() as run:
        mlflow.log_params(report["params"])
        # A lista de features é o que mais muda entre rodadas e o que mais
        # explica diferença de resultado: vai como parâmetro (para comparar na
        # tela) e como arquivo (para ler inteira).
        features = report.get("features", list(gold.FEATURES))
        mlflow.log_param("n_features", len(features))
        mlflow.log_param("features", ",".join(features))
        mlflow.log_dict(
            {
                "features": features,
                "categorical_features": report.get("categorical_features", []),
                "feature_groups": report.get("feature_groups", {}),
            },
            "features.json",
        )
        for target in model.TARGETS:
            section = report["targets"][target.name]
            mlflow.log_param(f"{target.name}.best_iteration", section["best_iteration"]["modelo"])
            knots = len(section.get("calibrator", {}).get("predicted", []))
            mlflow.log_param(f"{target.name}.calibrator.knots", knots)
            for name, by_split in section["metrics"].items():
                for split, values in by_split.items():
                    mlflow.log_metrics(
                        {f"{target.name}.{split}.{name}.{k}": v for k, v in values.items()}
                    )
            final = lgb.Booster(model_file=str(out / f"{target.model_stem}.txt"))
            mlflow.lightgbm.log_model(final, name=f"model_{target.name}")
        mlflow.log_artifact(str(out / "report.json"))
        return run.info.run_id


def load_scoring_models(
    settings: Settings,
) -> tuple[dict[str, lgb.Booster], dict[str, model.Calibrator], str]:
    """Modelos finais, recalibradores e a versão (a data do treino que os gerou)."""
    out = models_dir(settings)
    report = json.loads((out / "report.json").read_text("utf-8"))
    boosters = {
        target.score_col: lgb.Booster(model_file=str(out / f"{target.model_stem}.txt"))
        for target in model.TARGETS
    }
    calibrators = {
        target.score_col: model.Calibrator.from_dict(report["targets"][target.name]["calibrator"])
        for target in model.TARGETS
        if "calibrator" in report["targets"][target.name]
    }
    return boosters, calibrators, report["generated_at"]


def run_scoring(spark: SparkSession, settings: Settings) -> dt.date:
    """Pontua todas as células do mês de previsão.

    Grava ``gold.risk_scores`` (a previsão vigente, que o mapa lê) e a arquiva
    em ``gold.forecasts``, para ser conferida quando o mês chegar.
    """
    boosters, calibrators, version = load_scoring_models(settings)
    features = read_table(spark, settings, "gold", "segment_month_features")
    accidents = read_table(spark, settings, "silver", "accidents")

    ref_month = one_row(features.agg(F.max("ref_month")))[0]
    data_through = one_row(accidents.agg(F.max("occurred_date")))[0]
    calendar = gold.build_calendar(spark, ref_month, prospective.last_day(ref_month))
    grid = gold.build_scoring_grid(features, calendar, ref_month)
    write_table(model.score(grid, boosters, calibrators), settings, "gold", "risk_scores")
    scores = read_table(spark, settings, "gold", "risk_scores")
    prospective.archive_forecast(scores, settings, ref_month, version, data_through)
    return ref_month
