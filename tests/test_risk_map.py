from __future__ import annotations

import datetime as dt
import json
import re

import pandas as pd
import pytest

from risco_rodovias import corridors, risk_map

D = dt.date
REF = D(2026, 11, 1)


def track(uf: str, br: int, counts: dict[int, int], lon0: float, place: str) -> pd.DataFrame:
    """Corredor reto para leste, com ``counts`` acidentes graves por km conhecido."""
    known = pd.DataFrame(
        [
            {
                "uf": uf,
                "br": br,
                "km_segment": km,
                "latitude": -16.0,
                "longitude": lon0 + 0.009 * km,
                "municipio": place,
                **dict.fromkeys(corridors.COUNT_COLUMNS, 0),
                **dict.fromkeys(corridors.EXPECTED_COLUMNS, 0.0),
                "victims_36m": 2 * n,
                "severe_36m": n,
                "deaths_36m": n,
                "expected_severe": n / 100,
            }
            for km, n in counts.items()
        ]
    )
    return corridors.corridor_track(known)


@pytest.fixture
def tables():
    per_km = pd.concat(
        [
            track("MG", 251, {0: 4, 1: 0, 3: 2, 60: 2, 61: 0}, -43.0, "SALINAS </script>"),
            track("GO", 251, {5: 0, 6: 2}, -48.0, "CRISTALINA"),
            track("BA", 251, {8: 0, 9: 2}, -40.0, "ILHÉUS"),
        ],
        ignore_index=True,
    )
    rows = []
    for level, keys in (("uf", ["uf", "br"]), ("br", ["br"])):
        for _, group in per_km.groupby(keys):
            ufs = sorted(group["uf"].unique())
            uf = ufs[0] if level == "uf" else None
            rows.append(
                {
                    "level": level,
                    "corridor_id": corridors.corridor_id(251, uf),
                    "uf": uf,
                    "br": 251,
                    "ufs": ",".join(ufs),
                    **corridors.summarize_corridor(group, block_median_rate=0.1),
                }
            )
    summary = pd.DataFrame(rows)
    total = summary[summary["level"] == "uf"]
    for name in corridors.RATE_COLUMNS:
        mean = total[name].sum() / total["extent_km"].sum()
        summary[f"{name}_rel"] = (summary[name] / summary["extent_km"]) / mean if mean else None
    matrix = pd.DataFrame(
        [
            ("uf", "BR-251/MG", 251, 1, 0, 3, 2, 1, 0.2, 0.1, 5),
            ("uf", "BR-251/MG", 251, 7, 3, 9, 6, 4, 0.8, 0.4, 4),
        ],
        columns=["level", "corridor_id", "br", "dow", "window", *risk_map.MATRIX_COLUMNS, "n_days"],
    )
    return per_km, summary, matrix


def test_payload_carries_each_corridor_as_a_line_with_its_profile(tables):
    payload = risk_map.build_payload(*tables, REF)

    assert payload["month_label"] == "novembro de 2026"
    assert payload["history_from"] == {"12m": "novembro de 2025", "36m": "novembro de 2023"}
    assert payload["history_to"] == "outubro de 2026"
    assert [c["id"] for c in payload["corridors"]] == ["BR-251/BA", "BR-251/GO", "BR-251/MG"]

    mg = payload["corridors"][2]
    severe = risk_map.LAYERS.index("severe_36m")
    # Dois trechos contínuos (km 0 a 3 e km 60 a 61), seis quilômetros no total.
    assert mg["runs"] == [[0, 4], [60, 2]] and mg["ext"] == 6
    assert mg["raw"][severe] == [4, 0, 0, 2, 2, 0]
    assert mg["count"][severe] == 8.0 and mg["rate"][severe] == pytest.approx(8 / 6 * 100 / 3, 0.01)
    # Cada parte da linha: índice do primeiro km e coordenadas em diferenças.
    first, second = mg["parts"]
    scale = payload["coord_scale"]
    assert first[0] == 0 and len(first[1]) == 4 and second[0] == 4
    assert first[1][0] / scale == pytest.approx(-43.0) and first[2][0] / scale == -16.0
    assert sum(second[1]) / scale == pytest.approx(-43.0 + 0.009 * 61, abs=1e-4)
    # O nome do lugar só é repetido quando muda.
    assert mg["places"] == [[0, "Salinas </Script>"]]

    # A média móvel vai em décimos de "× a média nacional": a média, ponderada
    # pelos km, das contagens cruas é a própria média nacional.
    national = payload["national"]["per_km"][severe]
    assert national == pytest.approx(12 / 10)
    assert mg["smooth"][severe][4] == round(10 * (2 / 2) / national)
    assert payload["national"]["severe_share"] == 0.5
    assert payload["national"]["lethality"] == 50.0


def test_payload_orders_the_states_of_a_road_and_builds_the_time_matrix(tables):
    payload = risk_map.build_payload(*tables, REF)

    (road,) = payload["roads"]
    # BR-251 é transversal: o km cresce de leste (BA) para oeste (GO).
    assert [payload["corridors"][i]["uf"] for i in road["members"]] == ["BA", "MG", "GO"]
    assert road["id"] == "BR-251" and road["ext"] == 10

    mg = payload["corridors"][2]
    victims, expected = mg["matrix"][0], mg["matrix"][3]
    assert len(mg["matrix"]) == len(risk_map.MATRIX_COLUMNS) and len(victims) == 28
    assert victims[0] == 3 and victims[27] == 9 and sum(victims) == 12
    # A previsão vira média por dia: há 5 segundas e 4 domingos no mês.
    assert expected[0] == pytest.approx(0.2 / 5) and expected[27] == pytest.approx(0.8 / 4)
    assert payload["corridors"][0]["matrix"][0] == [0.0] * 28  # corredor sem célula


def test_write_map_embeds_valid_data_that_cannot_break_out_of_the_script(tables, tmp_path):
    out = tmp_path / "reports" / "mapa.html"
    n = risk_map.write_map(risk_map.build_payload(*tables, REF), out)
    html = out.read_text("utf-8")

    assert n == 3
    assert "/*__DATA__*/" not in html
    # O "</script>" do nome do município não pode fechar a tag de script.
    assert html.count("</script>") == 2
    payload = json.loads(re.search(r"const PAYLOAD = (.*);\n", html).group(1))
    assert payload["corridors"][2]["places"][0][1] == "Salinas </Script>"
    # O molde avisa que não há dado de tráfego e escapa o texto que vem dos dados.
    assert "não por veículo que passa" in html
    assert "const esc = " in html
