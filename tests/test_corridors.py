from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from risco_rodovias import corridors

D = dt.date
REF = D(2026, 11, 1)

SCHEMA = (
    "segment_id string, uf string, br int, km_segment int, occurred_date date, "
    "occurred_hour int, severity string, mortos int, feridos_graves int, tipo_acidente string, "
    "latitude double, longitude double, municipio string"
)


def accident(km, date, severity="leve", uf="MG", br=251, hour=8, deaths=None, lat=None, lon=None):
    """Linha no formato de silver.accidents. Por padrão a rodovia corre reta para leste."""
    return {
        "segment_id": f"{uf}-{br:03d}-{km:04d}",
        "uf": uf,
        "br": br,
        "km_segment": km,
        "occurred_date": date,
        "occurred_hour": hour,
        "severity": severity,
        "mortos": deaths if deaths is not None else int(severity == "fatal"),
        "feridos_graves": int(severity == "grave"),
        "tipo_acidente": "Colisão frontal",
        "latitude": -16.0 if lat is None else lat,
        # 0,009 grau de longitude é cerca de 1 km nesta latitude.
        "longitude": -43.0 + 0.009 * km if lon is None else lon,
        "municipio": "SALINAS" if km < 50 else "MONTES CLAROS",
    }


def known_km(km, lat=None, lon=None, **counts):
    """Linha de entrada de ``corridor_track``: um quilômetro conhecido."""
    row = {
        "uf": "MG",
        "br": 251,
        "km_segment": km,
        "latitude": -16.0 if lat is None else lat,
        "longitude": -43.0 + 0.009 * km if lon is None else lon,
        "municipio": "SALINAS",
        **dict.fromkeys(corridors.COUNT_COLUMNS, 0),
        **dict.fromkeys(corridors.EXPECTED_COLUMNS, 0.0),
    }
    return {**row, **counts}


def test_history_counts_victim_accidents_in_each_period_before_the_month(spark):
    rows = [
        accident(10, D(2026, 10, 31), "fatal", deaths=3),  # último dia dos 12 meses
        accident(10, D(2025, 11, 1), "grave"),  # primeiro dia dos 12 meses
        accident(10, D(2025, 10, 31), "leve"),  # 12 meses anteriores
        accident(10, D(2023, 11, 5), "leve"),  # só nos 36 meses
        accident(10, D(2023, 10, 31), "fatal"),  # antes dos 36 meses
        accident(10, D(2026, 11, 2), "fatal"),  # no mês de referência: não existe ainda
        accident(11, D(2026, 5, 1), "sem_vitima"),  # torna o km conhecido, sem contar
        accident(12, D(2026, 11, 20), "grave"),  # km que só aparece depois: fora
    ]
    history = corridors.build_km_history(spark.createDataFrame(rows, SCHEMA), REF)
    table = {r["km_segment"]: r for r in history.collect()}

    assert set(table) == {10, 11}
    km10 = table[10]
    assert (km10["victims_12m"], km10["severe_12m"], km10["deaths_12m"]) == (2, 2, 3)
    assert (km10["victims_prev12m"], km10["severe_prev12m"]) == (1, 0)
    assert (km10["victims_36m"], km10["severe_36m"], km10["deaths_36m"]) == (4, 2, 3)
    assert table[11]["victims_36m"] == 0 and table[11]["latitude"] == -16.0


def test_trace_drops_the_stray_point_and_breaks_where_the_road_really_jumps():
    km = np.arange(10, 40)
    lat = np.full(30, -16.0)
    lon = -43.0 + 0.009 * km
    lat[4] = -15.0  # um boletim a 110 km da rodovia
    lon[15:] += 1.0  # a quilometragem continua em outro lugar, 100 km a leste
    lat[29] = np.nan  # km sem coordenada

    parts = corridors.trace_parts(km, lat, lon)

    assert parts.tolist() == [0, 0, 0, 0, -1] + [0] * 10 + [1] * 14 + [-1]


def test_trace_keeps_a_small_jump_on_the_same_line():
    km = np.arange(10, 20)
    lat = np.full(10, -16.0)
    lon = -43.0 + 0.009 * km
    lon[5:] += 0.06  # marcos deslocados uns 6 km: impreciso, mas é a mesma rodovia

    assert set(corridors.trace_parts(km, lat, lon)) == {0}


def test_track_fills_the_kilometres_between_accidents_and_splits_at_long_gaps():
    known = pd.DataFrame(
        [
            known_km(10, severe_36m=3, expected_severe=0.3),
            known_km(13, severe_36m=0),
            known_km(14, severe_36m=6),
            # 40 km sem nenhum registro: outro trecho do corredor.
            known_km(54, severe_36m=1),
            known_km(56, severe_36m=1),
        ]
    )
    track = corridors.corridor_track(known).set_index("km_segment")

    assert track.index.tolist() == [10, 11, 12, 13, 14, 54, 55, 56]
    assert track["run"].tolist() == [0] * 5 + [1] * 3
    assert track["known"].tolist() == [True, False, False, True, True, True, False, True]
    # Quilômetro sem acidente entra com zero e coordenada interpolada.
    assert track.loc[11, "severe_36m"] == 0 and track.loc[11, "expected_severe"] == 0
    assert track.loc[11, "longitude"] == pytest.approx(-43.0 + 0.009 * 11, abs=1e-6)
    assert track.loc[55, "municipio"] == "SALINAS"
    # Cada trecho contínuo é uma parte da linha; a média móvel não atravessa a lacuna.
    assert track["part"].tolist() == [0] * 5 + [1] * 3
    assert track.loc[12, "severe_36m_smooth"] == pytest.approx(9 / 5)
    assert track.loc[55, "severe_36m_smooth"] == pytest.approx(2 / 3)


def test_concentration_tells_spread_from_hotspots_even_with_few_events():
    block_km = np.full(20, 10.0)
    spread = corridors.concentration(np.full(20, 5.0), block_km, seed=1)
    hotspot = corridors.concentration(np.array([100.0] + [0.0] * 19), block_km, seed=1)
    # Poucos eventos espalhados ao acaso têm Gini alto, mas não são "concentrados".
    sparse = np.random.default_rng(7).multinomial(30, np.full(20, 0.05)).astype(float)
    by_chance = corridors.concentration(sparse, block_km, seed=1)

    assert spread["concentration"] == 0.0 and spread["half_extent_share"] == 0.5
    assert hotspot["concentration"] > 0.9 and hotspot["half_extent_share"] == 0.05
    assert by_chance["gini"] > 0.3 and by_chance["concentration"] < 0.15
    assert corridors.classify_pattern(200, 100, spread["concentration"]) == "ponta_a_ponta"
    assert corridors.classify_pattern(200, 100, hotspot["concentration"]) == "pontos_criticos"
    assert corridors.classify_pattern(200, 100, 0.37) == "misto"
    # Corredor curto ou com poucos acidentes graves não é classificado.
    assert corridors.classify_pattern(30, 100, 0.0) == "sem_base"
    assert corridors.classify_pattern(200, 10, 0.0) == "sem_base"


def test_trend_only_calls_a_change_when_it_beats_the_noise():
    assert corridors.trend(130, 100)[2] == "alta"
    assert corridors.trend(100, 130)[2] == "queda"
    assert corridors.trend(110, 100)[2] == "estavel"
    assert corridors.trend(9, 3) == (None, None, "sem_base")  # triplicou, com 12 eventos
    change, z, _ = corridors.trend(130, 100)
    assert change == pytest.approx(0.3) and z == pytest.approx(30 / np.sqrt(230))


@pytest.fixture
def two_corridors(spark):
    """BR-251/MG com um acidente grave por km; BR-116/MG com todos em um km só."""
    rows = [accident(km, D(2026, 3, 1 + km % 28), "fatal") for km in range(100)]
    rows += [accident(km, D(2026, 3, 1), "sem_vitima", br=116) for km in range(0, 100, 5)]
    rows += [accident(40, D(2026, 3, 1 + i % 28), "grave", br=116) for i in range(100)]
    # A BR-251 continua em Goiás, com quilometragem própria.
    rows += [accident(km, D(2026, 6, 2), "leve", uf="GO", lon=-48.0 + 0.009 * km) for km in (0, 9)]
    accidents = spark.createDataFrame(rows, SCHEMA)
    scores = spark.createDataFrame(
        [
            ("MG-251-0010", D(2026, 11, 2), 0, 0.02, 0.01),  # segunda
            ("MG-251-0010", D(2026, 11, 9), 0, 0.04, 0.01),  # segunda
            ("MG-251-0010", D(2026, 11, 3), 2, 0.10, 0.05),  # terça
        ],
        "segment_id string, date date, window int, risk double, risk_severe double",
    )
    per_km = corridors.build_corridor_km(
        corridors.build_km_history(accidents, REF), corridors.expected_by_segment(scores)
    ).cache()
    return accidents, scores, per_km


def test_corridor_table_separates_end_to_end_risk_from_a_single_hotspot(two_corridors):
    _, _, per_km = two_corridors
    table = {r["corridor_id"]: r for r in corridors.build_corridors(per_km).collect()}

    assert set(table) == {"BR-251/MG", "BR-251/GO", "BR-116/MG", "BR-251", "BR-116"}
    spread, hotspot = table["BR-251/MG"], table["BR-116/MG"]
    # Mesma extensão e o mesmo número de acidentes graves: a taxa não os distingue.
    assert (spread["extent_km"], hotspot["extent_km"]) == (100, 96)
    assert spread["severe_36m"] == hotspot["severe_36m"] == 100
    assert spread["severe_36m_per_100km_year"] == pytest.approx(100 / 3)
    # O que distingue é como o risco se distribui ao longo do km.
    assert spread["pattern"] == "ponta_a_ponta" and hotspot["pattern"] == "pontos_criticos"
    assert spread["half_extent_share"] == pytest.approx(0.5)
    assert hotspot["half_extent_share"] < 0.11
    assert spread["extent_without_severe_share"] == 0.0
    assert hotspot["extent_without_severe_share"] > 0.85
    # Todo acidente da BR-251/MG matou alguém; nenhum da BR-116/MG.
    assert spread["deaths_per_100_accidents"] == 100.0 and hotspot["deaths_36m"] == 0
    assert spread["severe_share"] == 1.0
    assert spread["trend_severe"] == "alta" and spread["victims_prev12m"] == 0
    assert spread["expected_victims"] == pytest.approx(0.16)

    # Relativo à malha: as taxas por km dos corredores, ponderadas pela
    # extensão, voltam à média 1.
    by_uf = [r for r in table.values() if r["level"] == "uf"]
    extent = sum(r["extent_km"] for r in by_uf)
    assert sum(r["severe_36m_rel"] * r["extent_km"] for r in by_uf) == pytest.approx(extent)
    assert table["BR-251/GO"]["severe_36m_rel"] == 0.0

    # A rodovia inteira soma as UFs, cada uma com a própria quilometragem.
    road = table["BR-251"]
    assert road["level"] == "br" and road["ufs"] == "GO,MG" and road["uf"] is None
    assert road["extent_km"] == 110 and road["victims_36m"] == 102
    assert table["BR-251/GO"]["pattern"] == "sem_base"


def test_corridor_km_is_one_row_per_kilometre_with_the_forecast_attached(two_corridors):
    _, _, per_km = two_corridors
    rows = {(r["uf"], r["br"], r["km_segment"]): r for r in per_km.collect()}

    assert len(rows) == 100 + 96 + 10
    assert rows[("MG", 251, 10)]["expected_severe"] == pytest.approx(0.07)
    assert rows[("MG", 251, 11)]["expected_victims"] == 0.0
    # Na BR-116 só um km em cada cinco tem registro; os demais são preenchidos.
    assert rows[("MG", 116, 41)]["known"] is False and rows[("MG", 116, 41)]["part"] == 0
    assert rows[("MG", 116, 40)]["severe_36m_smooth"] == pytest.approx(100 / 11)


def test_time_matrix_puts_history_and_forecast_on_the_same_weekday_and_window(two_corridors):
    accidents, scores, _ = two_corridors
    matrix = corridors.build_corridor_time_matrix(accidents, scores, REF)
    cells = {(r["corridor_id"], r["dow"], r["window"]): r for r in matrix.collect()}

    # 2026-03-02 é segunda; os acidentes do exemplo são às 8h (janela 1).
    monday = cells[("BR-251/MG", 1, 1)]
    assert monday["victims_36m"] == monday["deaths_36m"] > 0
    assert sum(r["severe_36m"] for k, r in cells.items() if k[0] == "BR-251/MG") == 100
    # Previsão: duas segundas somadas, de madrugada.
    forecast = cells[("BR-251/MG", 1, 0)]
    assert forecast["expected_victims"] == pytest.approx(0.06) and forecast["n_days"] == 2
    assert forecast["victims_36m"] == 0
    assert cells[("BR-251/MG", 2, 2)]["expected_severe"] == pytest.approx(0.05)
    # O nível da rodovia inteira junta as UFs.
    assert cells[("BR-251", 2, 1)]["victims_36m"] >= 2  # os dois de Goiás são numa terça
    assert {r["level"] for r in cells.values()} == {"uf", "br"}
