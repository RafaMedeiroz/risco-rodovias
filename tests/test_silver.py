from __future__ import annotations

import datetime as dt

from risco_rodovias.bronze import build_bronze
from risco_rodovias.silver import build_silver
from tests.conftest import row, write_csv

INGESTED_AT = "2026-12-23 10:00:00"


def _silver(spark, tmp_path, files: dict[int, list[dict[str, str]]]):
    landing = tmp_path / "landing"
    for year, rows in files.items():
        write_csv(landing / f"year={year}" / f"datatran{year}.csv", rows)
    accidents, quarantine = build_silver(build_bronze(spark, landing, INGESTED_AT))
    return (
        {r["accident_id"]: r for r in accidents.collect()},
        {r["accident_id"]: r for r in quarantine.collect()},
    )


def test_types_segment_and_derived_columns(spark, tmp_path):
    ok, bad = _silver(spark, tmp_path, {2024: [row()]})
    assert not bad
    r = ok[1001]

    assert r["occurred_date"] == dt.date(2024, 3, 15)
    assert (r["occurred_hour"], r["occurred_minute"]) == (18, 40)
    assert r["occurred_at_local"] == dt.datetime(2024, 3, 15, 18, 40)
    assert r["km"] == 230.7 and r["km_segment"] == 230
    assert r["segment_id"] == "SP-116-0230"
    assert (r["latitude"], r["longitude"]) == (-23.5505, -46.6333)
    assert r["is_urban"] is True
    assert r["feridos_leves"] == 1 and r["severity"] == "leve"
    assert r["municipio"] == "SÃO PAULO"


def test_accepts_both_date_formats_and_decimal_separators(spark, tmp_path):
    ok, _ = _silver(
        spark,
        tmp_path,
        {
            2024: [
                row(id="1", data_inversa="2024-12-25", km="10,9", latitude="-8,05"),
                row(id="2", data_inversa="25/12/2024", km="10.9", latitude="-8.05"),
            ]
        },
    )
    assert ok[1]["occurred_date"] == ok[2]["occurred_date"] == dt.date(2024, 12, 25)
    assert ok[1]["km"] == ok[2]["km"] == 10.9
    assert ok[1]["latitude"] == ok[2]["latitude"] == -8.05


def test_severity_follows_worst_outcome(spark, tmp_path):
    ok, _ = _silver(
        spark,
        tmp_path,
        {
            2024: [
                row(id="1", mortos="1", feridos_graves="2", feridos_leves="1", feridos="3"),
                row(id="2", mortos="0", feridos_graves="1", feridos_leves="0", feridos="1"),
                row(id="3", mortos="0", feridos_graves="0", feridos_leves="0", feridos="0"),
            ]
        },
    )
    assert [ok[i]["severity"] for i in (1, 2, 3)] == ["fatal", "grave", "sem_vitima"]


def test_bad_coordinates_are_nulled_but_the_accident_is_kept(spark, tmp_path):
    ok, bad = _silver(
        spark,
        tmp_path,
        {
            2024: [
                row(id="1", latitude="23,55", longitude="46,63"),  # sem o sinal
                row(id="2", latitude="0", longitude="0"),
                row(id="3", latitude="", longitude=""),  # fonte não informou
            ]
        },
    )
    assert not bad
    for i in (1, 2, 3):
        assert ok[i]["latitude"] is None and ok[i]["longitude"] is None
        assert ok[i]["segment_id"] == "SP-116-0230"
    assert ok[1]["coords_rejected"] and ok[2]["coords_rejected"]
    assert ok[3]["coords_rejected"] is False


def test_rows_breaking_required_rules_go_to_quarantine_with_reasons(spark, tmp_path):
    ok, bad = _silver(
        spark,
        tmp_path,
        {
            2024: [
                row(id="1"),
                row(id="2", br="0"),
                row(id="3", data_inversa="31/02/2024"),
                row(id="4", uf="XX", km="-3"),
                row(id="5", horario="", br="NA"),
            ]
        },
    )
    assert set(ok) == {1}
    assert bad[2]["_reject_reasons"] == ["br_invalida"]
    assert bad[3]["_reject_reasons"] == ["data_invalida"]
    assert bad[4]["_reject_reasons"] == ["uf_invalida", "km_invalido"]
    assert bad[5]["_reject_reasons"] == ["hora_invalida", "br_invalida"]


def test_duplicate_accident_keeps_the_newest_file(spark, tmp_path):
    ok, _ = _silver(
        spark,
        tmp_path,
        {
            2023: [row(id="7", data_inversa="2023-12-31", mortos="0")],
            2024: [row(id="7", data_inversa="2023-12-31", mortos="1")],
        },
    )
    assert len(ok) == 1
    assert ok[7]["mortos"] == 1 and ok[7]["_source_year"] == 2024
