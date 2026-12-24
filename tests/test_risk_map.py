from __future__ import annotations

import datetime as dt
import json
import re

import pytest

from risco_rodovias import gold, risk_map

D = dt.date


@pytest.fixture
def inputs(spark):
    # Novembro de 2026: dia 2 é segunda e feriado (Finados), dia 3 é terça comum,
    # dia 7 é sábado.
    scores = spark.createDataFrame(
        [
            ("SP-116-0010", D(2026, 11, 3), 3, 0.004, 0.0003),
            ("SP-116-0010", D(2026, 11, 3), 0, 0.001, 0.0009),
            ("SP-116-0010", D(2026, 11, 7), 3, 0.002, 0.0003),
            ("SP-116-0010", D(2026, 11, 2), 3, 0.004, 0.0003),
            ("SP-116-0011", D(2026, 11, 3), 3, 0.001, 0.0003),
            ("SP-116-0099", D(2026, 11, 3), 3, 0.001, 0.0003),  # trecho sem coordenada
        ],
        "segment_id string, date date, window int, risk double, risk_severe double",
    )
    segments = spark.createDataFrame(
        [
            ("SP-116-0010", -23.5, -46.6, "REGISTRO </script>"),
            ("SP-116-0011", -23.6, -46.7, "CAJATI"),
            ("SP-116-0099", None, None, "JUQUIÁ"),
        ],
        "segment_id string, latitude double, longitude double, municipio string",
    )
    features = spark.createDataFrame(
        [
            ("SP-116-0010", D(2026, 10, 1), 99, 9, 9, 9, 9, 9),
            ("SP-116-0010", D(2026, 11, 1), 7, 3, 1, 4, 2, 0),
            ("SP-116-0011", D(2026, 11, 1), 0, 0, 0, 0, 0, 0),
            ("SP-116-0099", D(2026, 11, 1), 1, 0, 0, 0, 0, 0),
        ],
        "segment_id string, ref_month date, hist_victims_12m long, hist_severe_36m long, "
        "hist_deaths_36m long, hist_serious_injuries_36m long, hist_frontal_36m long, "
        "hist_pedestrian_36m long",
    )
    calendar = gold.build_calendar(spark, D(2026, 11, 1), D(2026, 11, 30))
    return scores, calendar, segments, features


def test_segment_risk_is_relative_to_the_month_mean_by_day_type_and_window(inputs):
    table = {r["segment_id"]: r for r in risk_map.segment_risk(*inputs).collect()}
    mean = (0.004 + 0.001 + 0.002 + 0.004 + 0.001 + 0.001) / 6

    assert set(table) == {"SP-116-0010", "SP-116-0011"}  # sem coordenada fica fora
    km10 = table["SP-116-0010"]
    assert km10["r3"] == pytest.approx(0.004 / mean)  # dia útil, 18h-24h
    assert km10["r0"] == pytest.approx(0.001 / mean)  # dia útil, 00h-06h
    # Sábado e feriado na segunda caem no mesmo grupo: média de 0,002 e 0,004.
    assert km10["r7"] == pytest.approx(0.003 / mean)
    assert km10["r1"] is None
    assert km10["hist_victims_12m"] == 7  # do retrato mais recente

    # A camada de acidente grave é relativa à média dela mesma: o trecho pode
    # ser o pior de madrugada numa camada e à noite na outra.
    mean_severe = (0.0009 + 5 * 0.0003) / 6
    assert km10["s0"] == pytest.approx(0.0009 / mean_severe)
    assert km10["s3"] == pytest.approx(0.0003 / mean_severe)
    assert km10["s0"] > km10["s3"] and km10["r0"] < km10["r3"]
    assert (km10["hist_severe_36m"], km10["hist_deaths_36m"]) == (3, 1)


def test_write_map_embeds_valid_data_that_cannot_break_out_of_the_script(inputs, tmp_path):
    out = tmp_path / "reports" / "mapa.html"
    n = risk_map.write_map(risk_map.segment_risk(*inputs), D(2026, 11, 1), out)
    html = out.read_text("utf-8")

    assert n == 2
    assert "/*__DATA__*/" not in html
    # O "</script>" do nome do município não pode fechar a tag de script.
    assert html.count("</script>") == 2
    payload = json.loads(re.search(r"const PAYLOAD = (.*);\n", html).group(1))
    assert payload["month_label"] == "novembro de 2026"
    row = next(r for r in payload["rows"] if r[2] == "SP-116-0010")
    assert row[:2] == [-46.6, -23.5]
    assert row[3] == "Registro </Script>"
    # Com vítima 12m; em 36m: graves, mortos, feridos graves, frontais, atropelamentos.
    assert row[4:10] == [7, 3, 1, 4, 2, 0]
    assert len(row) == 10 + 8 + 8  # histórico e as duas camadas
    assert row[10 + 1] == 0.0 and row[18 + 1] == 0.0  # sem previsão vira 0
    assert row[10 + 3] > row[10 + 0] and row[18 + 0] > row[18 + 3]
    # O molde lê o risco a partir da mesma posição em que ele foi gravado.
    assert payload["risk_start"] == 10
