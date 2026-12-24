from __future__ import annotations

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from risco_rodovias.bronze import CONTRACT_COLUMNS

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
