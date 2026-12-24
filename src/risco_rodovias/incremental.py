"""Carga incremental: regravar só o que a fonte mudou.

A PRF republica o arquivo do ano corrente todo mês, com o mês novo e correções
nos meses recentes. Os anos fechados quase nunca mudam. Recomputar e regravar
dez anos a cada atualização funciona, mas desperdiça a propriedade que torna o
incremental possível aqui: **o retrato de um trecho no mês M só depende de
acidentes anteriores a M**. Se a primeira diferença nos dados está em outubro
de 2026, nenhuma partição até outubro precisa ser tocada.

O estado de cada carga fica em ``<data>/lake/_state/``:

``bronze.json``  o hash do arquivo de cada ano na última carga. Só os anos cujo
                 hash mudou são lidos e trocados (``replaceWhere`` por ano).
``gold.json``    uma impressão digital dos acidentes de cada mês e as colunas
                 das tabelas. As partições ``ref_month`` anteriores ao primeiro
                 mês que mudou ficam como estão.

O silver continua sendo regravado inteiro: a deduplicação é global (o mesmo
acidente pode aparecer em dois arquivos anuais, e vale o mais recente) e são
700 mil linhas.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from risco_rodovias.config import Settings
from risco_rodovias.ingest import read_manifest

# Colunas do silver que as tabelas gold leem. Mudança em qualquer outra coluna
# não altera o gold e não deve disparar reprocessamento.
GOLD_INPUT_COLUMNS = (
    "accident_id",
    "segment_id",
    "occurred_date",
    "occurred_hour",
    "severity",
    "mortos",
    "feridos_graves",
    "tipo_acidente",
    "is_urban",
    "tipo_pista",
    "tracado_via",
    "municipio",
)


def state_path(settings: Settings, name: str) -> Path:
    return settings.data_root / "lake" / "_state" / f"{name}.json"


def load_state(settings: Settings, name: str) -> dict | None:
    path = state_path(settings, name)
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def save_state(settings: Settings, name: str, state: dict) -> None:
    path = state_path(settings, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), "utf-8")


def landing_hashes(landing_dir: Path) -> dict[str, str]:
    """Ano -> hash do arquivo baixado, lido do manifesto da ingestão.

    Ano sem manifesto (arquivo copiado à mão) tem o hash calculado na hora,
    sobre o conteúdo dos CSVs: tamanho e data não bastam, porque uma correção
    pode trocar um valor por outro do mesmo comprimento.
    """
    hashes = {}
    for year_dir in sorted(p for p in landing_dir.glob("year=*") if p.is_dir()):
        manifest = read_manifest(year_dir)
        if manifest is not None:
            mark = manifest.sha256
        else:
            digest = hashlib.sha256()
            for csv_path in sorted(year_dir.glob("*.csv")):
                digest.update(csv_path.name.encode())
                with csv_path.open("rb") as f:
                    while chunk := f.read(1024 * 1024):
                        digest.update(chunk)
            mark = f"sem-manifesto:{digest.hexdigest()}"
        hashes[year_dir.name.removeprefix("year=")] = mark
    return hashes


def changed_years(previous: dict | None, current: dict[str, str]) -> list[int]:
    """Anos cujo arquivo é novo ou mudou desde a última carga do bronze."""
    previous = previous or {}
    return sorted(int(year) for year, mark in current.items() if previous.get(year) != mark)


def month_fingerprints(accidents: DataFrame) -> dict[str, list[int]]:
    """Mês -> ``[número de acidentes, hash das linhas]``.

    O hash do mês é o XOR dos hashes das linhas: não depende da ordem e, ao
    contrário de uma soma, não estoura no modo ANSI.
    """
    row_hash = F.xxhash64(*[F.col(name) for name in GOLD_INPUT_COLUMNS])
    months = accidents.groupBy(F.date_format("occurred_date", "yyyy-MM").alias("month")).agg(
        F.count("*").alias("rows"), F.bit_xor(row_hash).alias("hash")
    )
    return {r["month"]: [int(r["rows"]), int(r["hash"])] for r in months.collect()}


def first_changed_month(
    previous: dict[str, list[int]] | None, current: dict[str, list[int]]
) -> dt.date | None:
    """Primeiro mês em que os acidentes diferem. ``None`` se nada mudou."""
    previous = previous or {}
    changed = [
        month for month in set(previous) | set(current) if previous.get(month) != current.get(month)
    ]
    if not changed:
        return None
    year, month = min(changed).split("-")
    return dt.date(int(year), int(month), 1)
