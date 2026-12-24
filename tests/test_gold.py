from __future__ import annotations

import datetime as dt

import pytest

from risco_rodovias import gold

D = dt.date


def accident(
    segment_km: int,
    date: dt.date,
    hour: int = 8,
    severity: str = "leve",
    br: int = 116,
    kind: str = "Colisão traseira",
):
    """Linha no formato de silver.accidents, só com o que o gold usa."""
    return {
        "segment_id": f"SP-{br:03d}-{segment_km:04d}",
        "uf": "SP",
        "br": br,
        "km_segment": segment_km,
        "occurred_date": date,
        "occurred_hour": hour,
        "severity": severity,
        "mortos": 1 if severity == "fatal" else 0,
        "feridos_graves": 2 if severity == "grave" else 0,
        "tipo_acidente": kind,
        "latitude": -23.0 - segment_km / 100,
        "longitude": -46.0,
        "is_urban": True,
        "tipo_pista": "Simples",
        "tracado_via": "Reta;Curva",
        "municipio": "REGISTRO",
    }


SCHEMA = (
    "segment_id string, uf string, br int, km_segment int, occurred_date date, "
    "occurred_hour int, severity string, mortos int, feridos_graves int, tipo_acidente string, "
    "latitude double, longitude double, "
    "is_urban boolean, tipo_pista string, tracado_via string, municipio string"
)


def frame(spark, rows):
    return spark.createDataFrame(rows, schema=SCHEMA)


@pytest.fixture
def accidents(spark):
    return frame(
        spark,
        [
            # km 10: acidentes em 2017-03, 2018-02 e 2018-02 (grave, 20h)
            accident(10, D(2017, 3, 5)),
            accident(10, D(2018, 2, 10)),
            accident(10, D(2018, 2, 20), hour=20, severity="grave", kind="Colisão frontal"),
            # km 11: vizinho com um acidente antigo e um sem vítima
            accident(11, D(2017, 6, 1), kind="Atropelamento de Pedestre"),
            accident(11, D(2018, 1, 15), severity="sem_vitima"),
            # km 50: aparece pela primeira vez em 2018-05
            accident(50, D(2018, 5, 9)),
            # outra rodovia, mesmo km: não é vizinho de ninguém acima
            accident(10, D(2017, 2, 1), br=101),
            # garante dados até 2018-06
            accident(10, D(2018, 6, 30), br=101),
        ],
    )


def snapshot(features, km: int, month: dt.date, br: int = 116):
    rows = features.where(
        (features.segment_id == f"SP-{br:03d}-{km:04d}") & (features.ref_month == month)
    ).collect()
    return rows[0] if rows else None


def test_snapshot_only_sees_accidents_before_the_month(accidents):
    features = gold.build_segment_month_features(accidents).cache()

    feb = snapshot(features, 10, D(2018, 2, 1))
    assert feb["hist_victims_12m"] == 1  # só o de 2017-03
    assert feb["hist_victims_3m"] == 0
    assert feb["months_since_last"] == 11

    mar = snapshot(features, 10, D(2018, 3, 1))
    assert mar["hist_victims_12m"] == 3 and mar["hist_victims_3m"] == 2
    assert mar["hist_severe_12m"] == 1
    assert (mar["hist_w1_12m"], mar["hist_w3_12m"]) == (2, 1)  # 08h e 20h
    assert mar["months_since_last"] == 1

    apr = snapshot(features, 10, D(2018, 4, 1))
    assert apr["hist_victims_12m"] == 2  # o de 2017-03 saiu da janela de 12 meses
    assert apr["hist_victims_36m"] == 3
    # Taxa de todo o período: 3 acidentes nos 14 meses desde o início dos dados.
    assert apr["hist_victims_all_rate"] == pytest.approx(3 / 14)
    assert apr["share_urban"] == 1.0 and apr["share_curve"] == 1.0


def test_severity_history_counts_accidents_and_people_before_the_month(accidents):
    features = gold.build_segment_month_features(accidents).cache()

    # O acidente grave é de 2018-02 (20h, 2 feridos graves): o retrato de
    # fevereiro ainda não pode saber dele.
    feb = snapshot(features, 10, D(2018, 2, 1))
    assert feb["hist_severe_36m"] == 0 and feb["hist_serious_injuries_36m"] == 0
    assert feb["share_severe"] == 0.0

    mar = snapshot(features, 10, D(2018, 3, 1))
    assert mar["hist_severe_36m"] == 1 and mar["hist_fatal_36m"] == 0
    assert (mar["hist_deaths_36m"], mar["hist_serious_injuries_36m"]) == (0, 2)
    assert (mar["hist_severe_w1_36m"], mar["hist_severe_w3_36m"]) == (0, 1)
    assert mar["share_severe"] == pytest.approx(1 / 3)  # 1 grave em 3 com vítima

    # O vizinho enxerga o acidente grave do km 10; o próprio km 10 não se conta.
    assert snapshot(features, 11, D(2018, 3, 1))["nbr5_severe_36m"] == 1
    assert mar["nbr5_severe_36m"] == 0


def test_accident_type_profile_only_counts_past_accidents_of_each_type(accidents):
    features = gold.build_segment_month_features(accidents).cache()

    # A colisão frontal do km 10 é de 2018-02: fevereiro ainda não a vê.
    feb = snapshot(features, 10, D(2018, 2, 1))
    assert feb["hist_frontal_36m"] == 0 and feb["share_frontal"] == 0.0

    mar = snapshot(features, 10, D(2018, 3, 1))
    assert mar["hist_frontal_36m"] == 1 and mar["hist_pedestrian_36m"] == 0
    assert mar["share_frontal"] == pytest.approx(1 / 3)
    assert mar["share_pedestrian"] == 0.0 and mar["share_run_off"] == 0.0
    # Cada trecho enxerga o tipo de acidente do vizinho, não o próprio.
    assert (mar["nbr5_pedestrian_36m"], mar["nbr5_frontal_36m"]) == (1, 0)
    km11 = snapshot(features, 11, D(2018, 3, 1))
    assert (km11["nbr5_frontal_36m"], km11["hist_pedestrian_36m"]) == (1, 1)
    assert km11["share_pedestrian"] == 1.0


def test_accident_type_matching_ignores_case_and_missing_values(spark):
    rows = [
        accident(10, D(2017, 1, 5), kind="COLISÃO FRONTAL"),
        accident(10, D(2017, 2, 5), kind=None),
        accident(10, D(2018, 3, 5), kind="Saída de leito carroçável"),
    ]
    features = gold.build_segment_month_features(frame(spark, rows))
    mar = snapshot(features, 10, D(2018, 3, 1))
    assert mar["hist_frontal_36m"] == 1 and mar["share_frontal"] == 0.5
    assert mar["share_run_off"] == 0.0  # a saída de pista é de março: ainda não conta


def test_no_snapshot_before_burn_in_or_before_first_accident(accidents):
    features = gold.build_segment_month_features(accidents).cache()
    months = {r["ref_month"] for r in features.select("ref_month").distinct().collect()}

    # Dados de 2017-02 a 2018-06: retratos de 2018-02 (12 meses depois) a 2018-07.
    assert min(months) == D(2018, 2, 1) and max(months) == D(2018, 7, 1)
    # O trecho só existe para o modelo depois do primeiro acidente dele.
    assert snapshot(features, 50, D(2018, 5, 1)) is None
    assert snapshot(features, 50, D(2018, 6, 1))["hist_victims_12m"] == 1


def test_accidents_without_victims_do_not_count_as_history(accidents):
    features = gold.build_segment_month_features(accidents)
    assert snapshot(features, 11, D(2018, 2, 1))["hist_victims_12m"] == 1


def test_neighbours_are_along_the_same_road(accidents):
    features = gold.build_segment_month_features(accidents).cache()
    km10 = snapshot(features, 10, D(2018, 3, 1))
    km11 = snapshot(features, 11, D(2018, 3, 1))

    assert km10["nbr2_victims_12m"] == km11["hist_victims_12m"] == 1
    assert km11["nbr2_victims_12m"] == km10["hist_victims_12m"] == 3
    assert km10["road_victims_12m"] == 4
    # BR-101 km 10 está no mesmo km, mas é outra rodovia.
    assert snapshot(features, 10, D(2018, 3, 1), br=101)["nbr5_victims_12m"] == 0


def test_segment_coordinate_is_the_median(spark):
    rows = [accident(10, D(2018, 1, d)) for d in (1, 2, 3)]
    rows[2]["latitude"] = 5.0  # ponto absurdo não arrasta o trecho
    segment = gold.build_segments(frame(spark, rows)).first()
    assert segment["latitude"] == pytest.approx(-23.1)
    assert segment["n_accidents"] == 3 and segment["first_accident_date"] == D(2018, 1, 1)


def test_calendar_marks_holidays_bridges_and_travel_eves():
    cal = gold.calendar_frame(D(2025, 4, 1), D(2025, 5, 31)).set_index("date")

    # Sexta-feira Santa (18) + fim de semana + Tiradentes (segunda, 21).
    for day in (18, 19, 20, 21):
        assert cal.loc[D(2025, 4, day), "is_long_weekend"]
    assert cal.loc[D(2025, 4, 17), "is_long_weekend_eve"]
    assert not cal.loc[D(2025, 4, 22), "is_long_weekend"]
    # 1º de maio numa quinta: a sexta é ponte.
    assert cal.loc[D(2025, 5, 1), "is_holiday"] and not cal.loc[D(2025, 5, 2), "is_holiday"]
    assert cal.loc[D(2025, 5, 2), "is_long_weekend"]
    assert cal.loc[D(2025, 4, 30), "is_long_weekend_eve"]
    # Fim de semana comum não é feriadão.
    assert cal.loc[D(2025, 4, 12), "is_weekend"] and not cal.loc[D(2025, 4, 12), "is_long_weekend"]
    assert cal.loc[D(2025, 4, 14), "dow"] == 1


def test_cells_keep_every_positive_and_weights_rebuild_the_grid(spark, accidents):
    features = gold.build_segment_month_features(accidents).cache()
    calendar = gold.build_calendar(spark, D(2018, 1, 1), D(2018, 7, 31))
    config = gold.SplitConfig(
        valid_start=D(2018, 5, 1),
        test_start=D(2018, 6, 1),
        holdout_start=D(2018, 7, 1),
        train_keep_permille=200,
        eval_keep_permille=500,
    )
    cells = gold.build_cells(accidents, features, calendar, config).cache()
    rows = cells.collect()

    # Cada célula aparece uma vez só.
    keys = [(r["segment_id"], r["date"], r["window"]) for r in rows]
    assert len(keys) == len(set(keys))

    # Positivos: os dois de 2018-02 no km 10 e o de 2018-06 na BR-101. O de
    # 2018-05 no km 50 fica fora, porque o trecho ainda não era conhecido.
    positives = {(r["segment_id"], r["date"], r["window"]) for r in rows if r["y"] == 1}
    assert positives == {
        ("SP-116-0010", D(2018, 2, 10), 1),
        ("SP-116-0010", D(2018, 2, 20), 3),
        ("SP-101-0010", D(2018, 6, 30), 1),
    }
    severe = {r["date"] for r in rows if r["y_severe"] == 1}
    assert severe == {D(2018, 2, 20)}

    # Os pesos reconstroem o tamanho da grade (com o ruído da amostragem).
    grid_size = gold.expand_cells(
        features.where(features.ref_month <= D(2018, 6, 1)).select("segment_id", "ref_month")
    ).count()
    assert sum(r["weight"] for r in rows) == pytest.approx(grid_size, rel=0.1)
    assert {r["weight"] for r in rows if r["y"] == 0} == {5.0, 2.0}
    # O hash que decidiu a amostra fica na linha: 20% no treino, 50% na avaliação.
    kept = {r["split"]: 0 for r in rows}
    for r in rows:
        if r["y"] == 0:
            kept[r["split"]] = max(kept[r["split"]], r["sample_bucket"])
    assert kept["train"] < 200 <= kept["valid"] < 500

    # Divisão temporal e features presentes.
    assert {r["split"] for r in rows} == {"train", "valid", "test"}
    assert all(r["date"] < D(2018, 5, 1) for r in rows if r["split"] == "train")
    assert set(gold.FEATURES) <= set(cells.columns)
    # A coordenada do trecho enxerga boletins futuros: não é feature nem coluna.
    assert not {"latitude", "longitude"} & set(cells.columns)
    # O perfil por tipo de acidente fica disponível, mas fora do modelo.
    assert set(gold.TYPE_PROFILE_FEATURES) <= set(cells.columns)
    assert not set(gold.TYPE_PROFILE_FEATURES) & set(gold.FEATURES)
    feb10 = next(r for r in rows if (r["date"], r["window"]) == (D(2018, 2, 10), 1))
    assert feb10["hist_victims_12m"] == 1 and feb10["hist_same_window_12m"] == 1
    # A célula do acidente grave não carrega a própria gravidade como feature.
    feb20 = next(r for r in rows if (r["date"], r["window"]) == (D(2018, 2, 20), 3))
    assert feb20["y_severe"] == 1
    assert feb20["hist_severe_36m"] == 0 and feb20["hist_severe_same_window_36m"] == 0


def test_sampling_is_deterministic(spark, accidents):
    features = gold.build_segment_month_features(accidents)
    calendar = gold.build_calendar(spark, D(2018, 1, 1), D(2018, 7, 31))

    def run():
        cells = gold.build_cells(accidents, features, calendar)
        return sorted((r["segment_id"], r["date"], r["window"]) for r in cells.collect())

    assert run() == run()
