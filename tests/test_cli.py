from __future__ import annotations

import pytest

from risco_rodovias import cli
from risco_rodovias.config import Settings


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
    assert recorded_steps[0][1] == {"years": None, "no_mlflow": False, "out": None}
    out = capsys.readouterr().out
    assert "[1/7] ingest" in out and "[7/7] map" in out and "pipeline concluído" in out


def test_run_can_skip_the_download_and_mlflow(recorded_steps, capsys):
    cli.main(["run", "--skip-ingest", "--no-mlflow"])

    assert [step for step, _ in recorded_steps] == list(cli.PIPELINE[1:])
    assert all(args["no_mlflow"] for _, args in recorded_steps)
    assert "[1/6] bronze" in capsys.readouterr().out


def test_every_pipeline_step_is_also_a_command():
    assert set(cli.PIPELINE) < set(cli.COMMANDS)


def test_tables_live_under_the_data_root(tmp_path):
    settings = Settings(data_root=tmp_path)
    assert settings.table_path("gold", "cells") == tmp_path / "lake" / "gold" / "cells"
    assert settings.landing_dir.is_relative_to(tmp_path)
    with pytest.raises(ValueError, match="Camada desconhecida"):
        settings.table_path("platinum", "x")
