from __future__ import annotations

import json

import pytest

from risco_rodovias.bronze import (
    CONTRACT_COLUMNS,
    build_bronze,
    normalize_column_name,
    sniff_csv_format,
)
from tests.conftest import row, write_csv

INGESTED_AT = "2026-12-23 10:00:00"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("horario", "horario"),
        ("Horário", "horario"),
        ("classificação_acidente", "classificacao_acidente"),
        ("condicao_metereologica", "condicao_meteorologica"),
        (" Tipo Pista ", "tipo_pista"),
        ("\ufeffid", "id"),
        ("ï»¿id", "id"),
    ],
)
def test_normalize_column_name(raw, expected):
    assert normalize_column_name(raw) == expected


def test_sniff_detects_latin1_and_utf8(tmp_path):
    latin = write_csv(tmp_path / "latin.csv", [row()], encoding="latin-1")
    utf8 = write_csv(tmp_path / "utf8.csv", [row()], encoding="utf-8", sep=",")
    assert sniff_csv_format(latin) == ("ISO-8859-1", ";")
    assert sniff_csv_format(utf8) == ("UTF-8", ",")


def test_bronze_aligns_files_with_different_headers(spark, tmp_path):
    landing = tmp_path / "landing"

    # 2023: grafia antiga da coluna de clima, uma coluna a mais, Latin-1.
    cols_2023 = [c for c in CONTRACT_COLUMNS if c != "condicao_meteorologica"]
    cols_2023 += ["condicao_metereologica", "coluna_nova"]
    write_csv(
        landing / "year=2023" / "datatran2023.csv",
        [{**row(id="1"), "condicao_metereologica": "Chuva", "coluna_nova": "x"}],
        columns=cols_2023,
    )
    # 2024: ordem invertida, sem a coluna uop, UTF-8.
    cols_2024 = [c for c in reversed(CONTRACT_COLUMNS) if c != "uop"]
    write_csv(
        landing / "year=2024" / "datatran2024.csv",
        [row(id="2")],
        columns=cols_2024,
        encoding="utf-8",
    )

    bronze = build_bronze(spark, landing, INGESTED_AT)
    rows = {r["id"]: r for r in bronze.collect()}

    assert bronze.columns[: len(CONTRACT_COLUMNS)] == list(CONTRACT_COLUMNS)
    assert set(rows) == {"1", "2"}

    # Valores caem na coluna certa apesar da ordem diferente.
    assert rows["2"]["uf"] == "SP" and rows["2"]["km"] == "230,7"
    # Acentos sobrevivem nas duas codificações.
    assert rows["1"]["municipio"] == "SÃO PAULO"
    assert rows["2"]["municipio"] == "SÃO PAULO"
    # Grafia antiga foi mapeada; coluna desconhecida foi preservada.
    assert rows["1"]["condicao_meteorologica"] == "Chuva"
    assert json.loads(rows["1"]["_rescued_data"]) == {"coluna_nova": "x"}
    assert rows["2"]["_rescued_data"] is None
    # Coluna ausente vira nulo, não erro.
    assert rows["2"]["uop"] is None
    # Linhagem.
    assert rows["1"]["_source_year"] == 2023 and rows["2"]["_source_year"] == 2024
    assert rows["2"]["_source_file"].endswith("datatran2024.csv")


def test_bronze_fails_on_empty_landing(spark, tmp_path):
    with pytest.raises(FileNotFoundError):
        build_bronze(spark, tmp_path / "vazio", INGESTED_AT)
