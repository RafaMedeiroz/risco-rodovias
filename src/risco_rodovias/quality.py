"""Regras de qualidade com limiar: o que derruba a execução.

A quarentena do silver separa a linha ruim da boa. Falta o passo seguinte:
decidir quando há linha ruim demais para confiar no lote. Um arquivo da PRF
que chega truncado, com o separador trocado ou com as coordenadas em outro
formato passaria pelo silver com 90% das linhas em quarentena, e o pipeline
seguiria treinando em cima do que sobrou.

Cada regra compara um número do lote com um limite. As regras rodam **antes**
da gravação: se alguma falha, a execução para e as tabelas anteriores ficam
como estavam. Os limites têm folga de 4 a 30 vezes sobre o que os arquivos de
2017 a 2026 mostram hoje (0,26% de quarentena no pior ano, 0,06% de coordenada
recusada), para pegar quebra de formato sem disparar com a oscilação normal.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Fração máxima de linhas de um arquivo anual em quarentena.
MAX_QUARANTINE_SHARE = 0.01
# Fração máxima de acidentes válidos de um ano sem coordenada aproveitável.
MAX_MISSING_COORDS_SHARE = 0.02
# Um ano fechado tem mais de 60 mil acidentes; menos que isto é arquivo cortado.
MIN_ROWS_COMPLETE_YEAR = 30_000


class QualityError(RuntimeError):
    """Uma ou mais regras de qualidade falharam."""


@dataclass(frozen=True)
class Check:
    rule: str
    scope: str
    value: float
    limit: float
    ok: bool

    def describe(self) -> str:
        status = "ok" if self.ok else "FALHOU"
        return f"{self.rule} [{self.scope}]: {self.value:g} (limite {self.limit:g}) {status}"


def silver_checks(
    accidents: DataFrame, quarantine: DataFrame, today: dt.date | None = None
) -> list[Check]:
    """Avalia as regras sobre o que o silver está prestes a gravar."""
    today = today or dt.datetime.now(dt.UTC).date()
    valid = {
        r["_source_year"]: r
        for r in accidents.groupBy("_source_year")
        .agg(
            F.count("*").alias("rows"),
            F.sum(F.col("latitude").isNull().cast("int")).alias("missing_coords"),
            F.max("occurred_date").alias("last_date"),
        )
        .collect()
    }
    rejected = {
        r["_source_year"]: r["count"] for r in quarantine.groupBy("_source_year").count().collect()
    }
    years = sorted(set(valid) | set(rejected))
    checks: list[Check] = []
    for year in years:
        rows = valid[year]["rows"] if year in valid else 0
        bad = rejected.get(year, 0)
        share = bad / (rows + bad)
        checks.append(
            Check(
                "quarentena", str(year), round(share, 5), MAX_QUARANTINE_SHARE,
                share <= MAX_QUARANTINE_SHARE,
            )
        )  # fmt: skip
        missing = valid[year]["missing_coords"] / rows if rows else 1.0
        checks.append(
            Check(
                "sem_coordenada", str(year), round(missing, 5), MAX_MISSING_COORDS_SHARE,
                missing <= MAX_MISSING_COORDS_SHARE,
            )
        )  # fmt: skip
        if year != years[-1]:  # o último ano ainda está em curso
            checks.append(
                Check(
                    "linhas_ano_fechado", str(year), rows, MIN_ROWS_COMPLETE_YEAR,
                    rows >= MIN_ROWS_COMPLETE_YEAR,
                )
            )  # fmt: skip

    total = accidents.count()
    duplicated = total - accidents.select("accident_id").distinct().count()
    checks.append(Check("ids_duplicados", "silver", duplicated, 0, duplicated == 0))
    last_dates = [valid[y]["last_date"] for y in valid if valid[y]["last_date"] is not None]
    future = sum(1 for d in last_dates if d > today)
    checks.append(Check("anos_com_data_futura", "silver", future, 0, future == 0))
    return checks


def enforce(checks: list[Check]) -> None:
    """Levanta ``QualityError`` listando todas as regras que falharam."""
    failed = [check for check in checks if not check.ok]
    if failed:
        lines = "\n".join(f"  - {check.describe()}" for check in failed)
        raise QualityError(f"{len(failed)} regra(s) de qualidade falharam:\n{lines}")
