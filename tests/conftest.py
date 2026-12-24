from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession

from risco_rodovias import gold, training
from risco_rodovias.bronze import CONTRACT_COLUMNS
from risco_rodovias.config import Settings

# Uma linha válida; cada teste troca só o que interessa.
BASE_ROW = {
    "id": "1001",
    "data_inversa": "2024-03-15",
    "dia_semana": "sexta-feira",
    "horario": "18:40:00",
    "uf": "SP",
    "br": "116",
    "km": "230,7",
    "municipio": "SÃO PAULO",
    "causa_acidente": "Reação tardia ou ineficiente do condutor",
    "tipo_acidente": "Colisão traseira",
    "classificacao_acidente": "Com Vítimas Feridas",
    "fase_dia": "Anoitecer",
    "sentido_via": "Crescente",
    "condicao_meteorologica": "Chuva",
    "tipo_pista": "Dupla",
    "tracado_via": "Reta",
    "uso_solo": "Sim",
    "pessoas": "3",
    "mortos": "0",
    "feridos_leves": "1",
    "feridos_graves": "0",
    "ilesos": "2",
    "ignorados": "0",
    "feridos": "1",
    "veiculos": "2",
    "latitude": "-23,5505",
    "longitude": "-46,6333",
    "regional": "SPRF-SP",
    "delegacia": "DEL01-SP",
    "uop": "UOP01-DEL01-SP",
}


def row(**overrides: str) -> dict[str, str]:
    return {**BASE_ROW, **overrides}


def write_csv(
    path: Path,
    rows: list[dict[str, str]],
    *,
    columns: list[str] | None = None,
    encoding: str = "latin-1",
    sep: str = ";",
) -> Path:
    """Grava um CSV no estilo da PRF: campos entre aspas, ``;`` e Latin-1."""
    columns = columns or list(CONTRACT_COLUMNS)
    lines = [sep.join(f'"{c}"' for c in columns)]
    for r in rows:
        lines.append(sep.join(f'"{r.get(c, "")}"' for c in columns))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(lines) + "\n").encode(encoding))
    return path


@pytest.fixture(scope="session")
def spark(tmp_path_factory) -> SparkSession:
    """A sessão dos testes é a do pipeline (``get_spark``), só que menor.

    Mesmo modo ANSI, mesmo fuso, Delta ligado e o mesmo interpretador nos
    workers Python, esteja ou não o ``.venv/bin`` no PATH.
    """
    from risco_rodovias.spark import get_spark

    patch = pytest.MonkeyPatch()
    patch.setenv("SPARK_MASTER", "local[2,3]")
    patch.setenv("RISCO_SHUFFLE_PARTITIONS", "2")
    patch.setenv("RISCO_DRIVER_MEMORY", "1g")
    patch.setenv("RISCO_SPARK_UI", "false")
    patch.setenv("RISCO_DATA_ROOT", str(tmp_path_factory.mktemp("spark")))
    session = get_spark("risco-rodovias-tests")
    patch.undo()
    yield session
    session.stop()


def synthetic_split(seed: int, n: int, date: dt.date) -> pd.DataFrame:
    """Células de mentira: o risco cresce com o histórico e, à noite, vira grave."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({name: rng.random(n) for name in gold.FEATURES})
    df["uf"] = rng.choice(["SP", "MG", "BA"], size=n)
    df["br"] = rng.choice([101.0, 116.0], size=n)
    df["km_segment"] = rng.integers(0, 60, size=n).astype(float)
    df["window"] = rng.integers(0, 4, size=n)
    df["dow"] = rng.integers(1, 8, size=n)
    df["month"] = date.month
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


@pytest.fixture(scope="session")
def splits():
    return {
        "train": synthetic_split(1, 6_000, dt.date(2023, 6, 1)),
        "valid": synthetic_split(2, 2_000, dt.date(2024, 6, 1)),
        "test": synthetic_split(3, 2_000, dt.date(2025, 6, 1)),
        "holdout": synthetic_split(4, 2_000, dt.date(2026, 6, 1)),
    }


@pytest.fixture(scope="session")
def report(splits, tmp_path_factory):
    patch = pytest.MonkeyPatch()
    patch.setattr(training, "load_split", lambda spark, settings, split: splits[split])
    settings = Settings(data_root=tmp_path_factory.mktemp("treino"))
    result = training.run_training(None, settings, n_boot=30)
    patch.undo()
    return result, settings
