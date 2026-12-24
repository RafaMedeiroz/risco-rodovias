"""Etapas de treino e pontuação: ligam as tabelas gold ao modelo.

``run_training`` treina um modelo por alvo, compara cada um com os baselines
                 e grava modelos e relatório.
``run_scoring``  pontua o mês seguinte ao fim dos dados, que é a previsão.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from risco_rodovias import gold, model
from risco_rodovias.config import Settings
from risco_rodovias.spark import read_table, write_table

EVAL_SPLITS = ("valid", "test", "holdout")
_LABEL_COLUMNS = ("y", "y_severe", "weight", "date", "sample_bucket")


def models_dir(settings: Settings) -> Path:
    return settings.data_root / "models"


def load_split(spark: SparkSession, settings: Settings, split: str) -> pd.DataFrame:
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
    data: dict[str, pd.DataFrame], predict: Callable[[pd.DataFrame], np.ndarray]
) -> Predictions:
    return {split: predict(data[split]) for split in EVAL_SPLITS}


def _train_target(
    data: dict[str, pd.DataFrame],
    target: model.Target,
    rates: dict[str, float],
    references: dict[str, Predictions],
    ablate_time: bool,
) -> tuple[dict, lgb.Booster, Predictions]:
    """Treina e avalia um alvo.

    Devolve a seção dele no relatório, o modelo e as previsões do modelo, que
    servem de referência para o alvo seguinte.
    """
    train, valid = data["train"], data["valid"]

    def metrics_for(predictions: Predictions) -> dict[str, dict[str, float]]:
        return {
            split: model.evaluate(
                data[split][target.label].to_numpy(),
                predictions[split],
                data[split]["weight"].to_numpy(),
            )
            for split in EVAL_SPLITS
        }

    results: dict[str, dict] = {}
    tuned = [b.tuned(valid, target.label) for b in model.baselines(target, rates)]
    for baseline in tuned:
        results[baseline.name] = metrics_for(_predict_splits(data, baseline.predict))
    for name, predictions in references.items():
        results[name] = metrics_for(predictions)

    best_iteration: dict[str, int] = {}
    if ablate_time:
        # Mesmo algoritmo, sem saber *quando*: separa o que o modelo ganha por
        # conhecer melhor o trecho do que ganha por conhecer o horário e o
        # calendário.
        static = model.fit(train, valid, model.STATIC_FEATURES, target.label)
        results["modelo_sem_tempo"] = metrics_for(
            _predict_splits(data, lambda df: model.predict(static, df))
        )
        best_iteration["modelo_sem_tempo"] = static.best_iteration

    booster = model.fit(train, valid, gold.FEATURES, target.label)
    predictions = _predict_splits(data, lambda df: model.predict(booster, df))
    results["modelo"] = metrics_for(predictions)
    best_iteration["modelo"] = booster.best_iteration

    test = data["test"]
    calibration = model.calibration_table(
        test[target.label].to_numpy(), predictions["test"], test["weight"].to_numpy()
    )
    section = {
        "description": f"{target.description} na célula (trecho, data, janela de 6h)",
        "train_base_rate": rates[target.label],
        "baseline_pseudo_counts": {b.name: b.pseudo for b in tuned},
        "best_iteration": best_iteration,
        "metrics": results,
        "feature_importance": model.feature_importance(booster),
        "calibration_test": calibration.to_dict(orient="records"),
    }
    return section, booster, predictions


def scoring_sample(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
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


def run_training(spark: SparkSession, settings: Settings) -> dict:
    data = {split: load_split(spark, settings, split) for split in ("train", *EVAL_SPLITS)}
    train = data["train"]
    rates = {
        target.label: float((train[target.label] * train["weight"]).sum() / train["weight"].sum())
        for target in model.TARGETS
    }

    report = {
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
        "targets": {},
    }

    victims, victims_booster, victims_predictions = _train_target(
        data, model.VICTIMS, rates, references={}, ablate_time=True
    )
    # O modelo de acidente com vítima, convertido pela fração média de acidentes
    # que são graves, é a referência mais dura para o segundo alvo: mostra se
    # um modelo dedicado sabe algo sobre *gravidade* além de saber onde e
    # quando há mais acidentes.
    severe_share = rates[model.SEVERE.label] / rates[model.VICTIMS.label]
    rescaled = {split: p * severe_share for split, p in victims_predictions.items()}
    severe, severe_booster, _ = _train_target(
        data,
        model.SEVERE,
        rates,
        references={"modelo_vitima_reescalado": rescaled},
        ablate_time=False,
    )
    report["targets"] = {model.VICTIMS.name: victims, model.SEVERE.name: severe}
    evaluated = {model.VICTIMS: victims_booster, model.SEVERE: severe_booster}

    # As métricas acima são dos modelos que nunca viram 2024 em diante. Os
    # modelos que vão pontuar o futuro são outros: mesmo algoritmo e mesmo
    # número de árvores, treinados com todos os anos, para não desperdiçar os
    # mais recentes. Por construção eles não têm avaliação própria.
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
        for target in model.TARGETS:
            section = report["targets"][target.name]
            mlflow.log_param(f"{target.name}.best_iteration", section["best_iteration"]["modelo"])
            for name, by_split in section["metrics"].items():
                for split, values in by_split.items():
                    mlflow.log_metrics(
                        {f"{target.name}.{split}.{name}.{k}": v for k, v in values.items()}
                    )
            final = lgb.Booster(model_file=str(out / f"{target.model_stem}.txt"))
            mlflow.lightgbm.log_model(final, name=f"model_{target.name}")
        mlflow.log_artifact(str(out / "report.json"))
        return run.info.run_id


def run_scoring(spark: SparkSession, settings: Settings) -> dt.date:
    """Pontua todas as células do mês de previsão e grava ``gold.risk_scores``."""
    boosters = {
        target.score_col: lgb.Booster(
            model_file=str(models_dir(settings) / f"{target.model_stem}.txt")
        )
        for target in model.TARGETS
    }
    features = read_table(spark, settings, "gold", "segment_month_features")
    segments = read_table(spark, settings, "gold", "segments")

    ref_month = features.agg(F.max("ref_month")).first()[0]
    calendar = gold.build_calendar(spark, ref_month, _last_day(ref_month))
    grid = gold.build_scoring_grid(features, segments, calendar, ref_month)
    write_table(model.score(grid, boosters), settings, "gold", "risk_scores")
    return ref_month


def _last_day(month_start: dt.date) -> dt.date:
    next_month = (month_start.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return next_month - dt.timedelta(days=1)
