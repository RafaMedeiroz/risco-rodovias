from __future__ import annotations

import datetime as dt
import json
import zipfile

import pytest

from risco_rodovias import cli, quality
from risco_rodovias.config import Settings
from risco_rodovias.ingest import Sources
from risco_rodovias.spark import read_table

from .conftest import row, write_csv


def test_parse_years_accepts_ranges_and_lists():
    assert cli._parse_years("2017-2019,2024") == [2017, 2018, 2019, 2024]
    assert cli._parse_years("2025") == [2025]


@pytest.fixture
def recorded_steps(monkeypatch, tmp_path):
    """Troca cada etapa por um registro da chamada: testa a orquestração, não as etapas."""
    calls: list[tuple[str, dict]] = []
    for step in cli.PIPELINE:
        monkeypatch.setitem(
            cli.COMMANDS, step, lambda args, settings, step=step: calls.append((step, vars(args)))
        )
    monkeypatch.setenv("RISCO_DATA_ROOT", str(tmp_path))
    return calls


def test_run_executes_every_step_in_order(recorded_steps, capsys):
    cli.main(["run"])

    assert [step for step, _ in recorded_steps] == list(cli.PIPELINE)
    # Cada etapa recebe os argumentos que espera, com os padrões.
    assert recorded_steps[0][1] == {
        "years": None,
        "no_mlflow": False,
        "out": None,
        "full": False,
        "fast": False,
    }
    out = capsys.readouterr().out
    assert "[1/8] ingest" in out and "[8/8] map" in out and "pipeline concluído" in out


def test_run_can_skip_the_download_and_mlflow(recorded_steps, capsys):
    cli.main(["run", "--skip-ingest", "--no-mlflow", "--full", "--fast"])

    assert [step for step, _ in recorded_steps] == list(cli.PIPELINE[1:])
    assert all(args["no_mlflow"] and args["full"] and args["fast"] for _, args in recorded_steps)
    assert "[1/7] bronze" in capsys.readouterr().out


def test_every_pipeline_step_is_also_a_command():
    assert set(cli.PIPELINE) < set(cli.COMMANDS)
    assert {"tune", "verify"} < set(cli.COMMANDS)


def test_tables_live_under_the_data_root(tmp_path):
    settings = Settings(data_root=tmp_path)
    assert settings.table_path("gold", "cells") == tmp_path / "lake" / "gold" / "cells"
    assert settings.landing_dir.is_relative_to(tmp_path)
    with pytest.raises(ValueError, match="Camada desconhecida"):
        settings.table_path("platinum", "x")


def test_ingest_command_downloads_the_requested_years(tmp_path, monkeypatch, capsys):
    remote = tmp_path / "remote"
    remote.mkdir()
    with zipfile.ZipFile(remote / "datatran2024.zip", "w") as archive:
        archive.writestr("datatran2024.csv", "id;uf\n1;SP\n")
    sources = Sources("teste", f"{remote.as_uri()}/{{file_id}}", {2024: "datatran2024.zip"})
    monkeypatch.setattr("risco_rodovias.ingest.load_sources", lambda: sources)
    monkeypatch.setenv("RISCO_DATA_ROOT", str(tmp_path / "data"))

    cli.main(["ingest", "--years", "2024"])

    assert "2024: novo" in capsys.readouterr().out
    assert (tmp_path / "data/landing/prf/datatran/year=2024/datatran2024.csv").exists()


# ------------------------------------------------------------ ponta a ponta

YEARS = range(2017, 2027)


def year_rows(year: int, extra: int = 0) -> list[dict[str, str]]:
    """Cerca de 120 acidentes por ano em 10 km da BR-116/SP; o km 3 é o pior, à noite."""
    rows = []
    last_month = 10 if year == 2026 else 12  # como a fonte hoje: 2026 vai até outubro
    for i in range(120 + extra):
        km = 3 if i % 3 == 0 else i % 10
        severe = i % 4 == 0
        rows.append(
            row(
                id=str(year * 1000 + i),
                data_inversa=f"{year}-{1 + i % last_month:02d}-{1 + (i * 7) % 28:02d}",
                horario="20:15:00" if km == 3 else f"{(i * 5) % 24:02d}:30:00",
                br="116",
                km=f"{km},{i % 10}",
                feridos_leves="0" if severe else "1",
                feridos_graves="1" if severe else "0",
                mortos="1" if i % 16 == 0 else "0",
                latitude=f"-23,{5000 + km * 90}",
                longitude="-46,6333",
            )
        )
    return rows


def run(*argv: str) -> None:
    cli.main(list(argv))


@pytest.fixture(scope="module")
def pipeline(spark, tmp_path_factory):
    """O pipeline inteiro, uma vez, sobre dez anos de acidentes de mentira."""
    root = tmp_path_factory.mktemp("ponta_a_ponta")
    patch = pytest.MonkeyPatch()
    patch.setenv("RISCO_DATA_ROOT", str(root / "data"))
    patch.chdir(root)
    patch.setattr(quality, "MIN_ROWS_COMPLETE_YEAR", 50)
    settings = Settings.from_env()
    for year in YEARS:
        write_csv(settings.landing_dir / f"year={year}" / f"datatran{year}.csv", year_rows(year))
    capture = tmp_path_factory.mktemp("saida") / "run.txt"
    with capture.open("w") as out, pytest.MonkeyPatch.context() as echo:
        echo.setattr("sys.stdout", out)
        run("run", "--skip-ingest", "--fast", "--no-mlflow")
    yield settings, capture.read_text(), root
    patch.undo()


def test_pipeline_runs_end_to_end_on_small_data(spark, pipeline):
    settings, output, root = pipeline

    for number, step in enumerate(cli.PIPELINE[1:], start=1):
        assert f"[{number}/7] {step}" in output
    assert "bronze: carregado todos os anos" in output and "bronze 2026: 120 linhas" in output
    assert "silver: 1,200 acidentes válidos, 0 em quarentena" in output
    assert "gold: 10 trechos" in output
    assert "=== alvo: acidente com vítima" in output and "top10%" in output
    assert "células pontuadas para 2026-11; previsão arquivada" in output
    assert "corridors: 1 corredores (rodovia por UF) e 1 rodovias, 10 km" in output
    assert "map: 1 corredores em reports/mapa_corredores_2026-11.html" in output

    # Cada camada ficou onde devia, com o que devia.
    cells = read_table(spark, settings, "gold", "cells")
    assert {r["split"] for r in cells.select("split").distinct().collect()} == {
        "train", "valid", "test", "holdout",
    }  # fmt: skip
    assert cells.where("y = 1").count() > 500  # as células com acidente, depois do 1º ano
    scores = read_table(spark, settings, "gold", "risk_scores")
    assert scores.count() == 10 * 30 * 4  # 10 trechos, novembro, 4 janelas
    corridor = read_table(spark, settings, "gold", "corridors").where("level = 'uf'").first()
    assert corridor["corridor_id"] == "BR-116/SP" and corridor["extent_km"] == 10
    assert corridor["deaths_36m"] > 0 and corridor["expected_victims"] > 0
    report = json.loads((settings.data_root / "models" / "report.json").read_text("utf-8"))
    assert report["targets"]["vitima"]["metrics"]["modelo"]["test"]["capture_at_10"] > 0.1
    html = (root / "reports" / "mapa_corredores_2026-11.html").read_text("utf-8")
    assert '"id":"BR-116/SP"' in html and "novembro de 2026" in html


def test_rerunning_without_new_data_rewrites_nothing(spark, pipeline, capsys):
    settings, _, _ = pipeline
    versions = {
        name: read_delta_version(spark, settings, layer, name)
        for layer, name in (("bronze", "accidents_raw"), ("gold", "cells"))
    }

    run("bronze")
    run("gold")

    out = capsys.readouterr().out
    assert "bronze: nenhum arquivo novo ou alterado na landing" in out
    assert "gold: os acidentes não mudaram desde a última carga; nada a regravar" in out
    assert versions == {
        name: read_delta_version(spark, settings, layer, name)
        for layer, name in (("bronze", "accidents_raw"), ("gold", "cells"))
    }


def test_forecast_cannot_be_verified_before_the_month_arrives(pipeline):
    with pytest.raises(SystemExit, match="2026-11 ainda não chegou"):
        run("verify")


def test_republished_year_is_loaded_incrementally_and_matches_a_full_rebuild(
    spark, pipeline, capsys
):
    settings, _, _ = pipeline
    # A PRF republica 2026 com cinco acidentes a mais, espalhados pelo ano.
    write_csv(settings.landing_dir / "year=2026" / "datatran2026.csv", year_rows(2026, extra=5))
    old_file = cell_files(settings, "ref_month=2025-06-01")

    run("bronze")
    run("silver")
    run("gold")

    out = capsys.readouterr().out
    assert "bronze: carregado 2026" in out and "bronze 2026: 125 linhas" in out
    assert "bronze 2025: 120 linhas" in out
    # O primeiro acidente novo é de janeiro de 2026: nada antes disso é regravado.
    assert "gold: incremental a partir de 2026-01" in out
    assert cell_files(settings, "ref_month=2025-06-01") == old_file
    incremental = table_summary(spark, settings)

    run("gold", "--full")
    assert table_summary(spark, settings) == incremental
    assert "incremental" not in capsys.readouterr().out


def test_bad_batch_is_rejected_and_the_previous_silver_is_kept(spark, pipeline):
    settings, _, _ = pipeline
    before = read_table(spark, settings, "silver", "accidents").count()
    # Arquivo de 2025 chega com as datas em um formato que o silver não conhece.
    broken = [{**r, "data_inversa": "15.03.2025"} for r in year_rows(2025)]
    write_csv(settings.landing_dir / "year=2025" / "datatran2025.csv", broken)
    run("bronze")

    with pytest.raises(quality.QualityError, match=r"quarentena \[2025\]: 1 \(limite 0.01\)"):
        run("silver")

    assert read_table(spark, settings, "silver", "accidents").count() == before


def test_tune_command_prints_a_ranking_per_target(pipeline, capsys):
    run("tune", "--trials", "2")

    out = capsys.readouterr().out
    assert "busca de hiperparâmetros: vitima (2 configurações)" in out
    assert "(atual)" in out and "busca de hiperparâmetros: grave" in out


def read_delta_version(spark, settings, layer, name) -> int:
    from delta.tables import DeltaTable

    table = DeltaTable.forPath(spark, str(settings.table_path(layer, name)))
    return table.history(1).first()["version"]


def cell_files(settings: Settings, partition: str) -> list[tuple[str, int]]:
    folder = settings.table_path("gold", "cells") / partition
    return sorted((p.name, p.stat().st_mtime_ns) for p in folder.glob("*.parquet"))


def table_summary(spark, settings) -> dict:
    """Retrato das duas tabelas incrementais, para comparar com a recarga total."""
    from pyspark.sql import functions as F

    cells = read_table(spark, settings, "gold", "cells")
    features = read_table(spark, settings, "gold", "segment_month_features")
    return {
        "cells": cells.agg(
            F.count("*"),
            F.sum("y"),
            F.sum("y_severe"),
            F.sum("hist_victims_36m"),
            F.sum("nbr5_victims_12m"),
            F.sum(F.xxhash64("segment_id", "date", "window") % 1000),
        ).first(),  # fmt: skip
        "features": features.agg(
            F.count("*"),
            F.sum("hist_victims_12m"),
            F.sum("road_victims_12m"),
            F.max("ref_month"),
            F.sum("months_since_last"),
        ).first(),  # fmt: skip
        "last_cell": cells.agg(F.max("date")).first()[0] == dt.date(2026, 10, 28),
    }
