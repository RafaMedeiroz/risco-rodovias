from __future__ import annotations

import datetime as dt

import pytest

from risco_rodovias import quality

D = dt.date
VALID = "accident_id long, _source_year int, occurred_date date, latitude double"
REJECTED = "_source_year int"


def batch(spark, valid, rejected):
    return spark.createDataFrame(valid, VALID), spark.createDataFrame(rejected, REJECTED)


def good_rows(year, n, start_id=0):
    return [(start_id + i, year, D(year, 3, 1), -23.5) for i in range(n)]


def test_a_normal_batch_passes_every_rule(spark, monkeypatch):
    monkeypatch.setattr(quality, "MIN_ROWS_COMPLETE_YEAR", 100)
    valid = good_rows(2025, 400) + good_rows(2026, 300, start_id=1000)
    checks = quality.silver_checks(*batch(spark, valid, [(2025,), (2026,)]), today=D(2026, 12, 1))

    assert all(check.ok for check in checks)
    by_rule = {(c.rule, c.scope): c for c in checks}
    assert by_rule[("quarentena", "2025")].value == pytest.approx(1 / 401, abs=1e-5)
    # O ano em curso não é cobrado pelo tamanho de um ano fechado.
    assert ("linhas_ano_fechado", "2025") in by_rule
    assert ("linhas_ano_fechado", "2026") not in by_rule
    quality.enforce(checks)  # não levanta


def test_a_broken_file_fails_with_every_violated_rule_listed(spark, monkeypatch):
    monkeypatch.setattr(quality, "MIN_ROWS_COMPLETE_YEAR", 100)
    valid = (
        good_rows(2024, 400)
        + good_rows(2025, 30, start_id=1000)  # arquivo cortado
        + [(2000 + i, 2026, D(2026, 3, 1), None) for i in range(20)]  # coordenada perdida
        + [(2000, 2026, D(2027, 1, 1), -23.5)]  # id repetido e data no futuro
    )
    rejected = [(2025,)] * 30  # metade do arquivo em quarentena
    checks = quality.silver_checks(*batch(spark, valid, rejected), today=D(2026, 12, 1))

    failed = {(c.rule, c.scope) for c in checks if not c.ok}
    assert failed == {
        ("quarentena", "2025"),
        ("linhas_ano_fechado", "2025"),
        ("sem_coordenada", "2026"),
        ("ids_duplicados", "silver"),
        ("anos_com_data_futura", "silver"),
    }
    with pytest.raises(quality.QualityError, match="5 regra") as error:
        quality.enforce(checks)
    assert "quarentena [2025]: 0.5 (limite 0.01) FALHOU" in str(error.value)


def test_a_year_that_only_has_rejected_rows_is_still_checked(spark):
    checks = quality.silver_checks(*batch(spark, good_rows(2026, 10), [(2025,)] * 5))
    by_rule = {(c.rule, c.scope): c for c in checks}
    assert by_rule[("quarentena", "2025")].value == 1.0
    assert not by_rule[("linhas_ano_fechado", "2025")].ok
