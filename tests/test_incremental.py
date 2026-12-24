from __future__ import annotations

import datetime as dt
import json

from risco_rodovias import incremental
from risco_rodovias.config import Settings

D = dt.date
SCHEMA = (
    ", ".join(
        f"{name} {'date' if name == 'occurred_date' else 'string'}"
        for name in incremental.GOLD_INPUT_COLUMNS
    )
    + ", causa_acidente string"
)


def accident(accident_id, date, severity="leve", cause="x"):
    row = dict.fromkeys(incremental.GOLD_INPUT_COLUMNS, "a")
    return {**row, "accident_id": str(accident_id), "occurred_date": date, "severity": severity,
            "causa_acidente": cause}  # fmt: skip


def test_bronze_reloads_only_the_years_whose_file_changed(tmp_path):
    for year, sha in ((2025, "aaa"), (2026, "bbb")):
        folder = tmp_path / f"year={year}"
        folder.mkdir()
        (folder / "_manifest.json").write_text(
            json.dumps(
                {
                    "year": year,
                    "file_id": "f",
                    "sha256": sha,
                    "zip_bytes": 1,
                    "csv_files": ["x.csv"],
                    "downloaded_at": "2026-12-01T00:00:00+00:00",
                }
            )  # fmt: skip
        )
    (tmp_path / "year=2027").mkdir()  # copiado à mão, sem manifesto
    (tmp_path / "year=2027" / "x.csv").write_text("id\n1\n")

    current = incremental.landing_hashes(tmp_path)
    assert (current["2025"], current["2026"]) == ("aaa", "bbb")
    assert current["2027"].startswith("sem-manifesto:")
    assert incremental.changed_years(None, current) == [2025, 2026, 2027]
    assert incremental.changed_years(current, current) == []
    # A PRF republica 2026: só ele volta a ser carregado.
    assert incremental.changed_years({**current, "2026": "antigo"}, current) == [2026]
    # Sem manifesto, vale o conteúdo: mesma quantidade de bytes, outro valor.
    (tmp_path / "year=2027" / "x.csv").write_text("id\n2\n")
    assert incremental.changed_years(current, incremental.landing_hashes(tmp_path)) == [2027]


def test_state_round_trips_and_missing_state_means_full_load(tmp_path):
    settings = Settings(data_root=tmp_path)
    assert incremental.load_state(settings, "gold") is None
    incremental.save_state(settings, "gold", {"months": {"2026-10": [3, -5]}})
    assert incremental.load_state(settings, "gold") == {"months": {"2026-10": [3, -5]}}
    assert incremental.state_path(settings, "gold").parent.name == "_state"


def test_first_changed_month_sees_new_corrected_and_removed_accidents(spark):
    def fingerprints(rows):
        return incremental.month_fingerprints(spark.createDataFrame(rows, SCHEMA))

    base = [accident(1, D(2026, 8, 5)), accident(2, D(2026, 9, 7)), accident(3, D(2026, 10, 9))]
    before = fingerprints(base)
    assert set(before) == {"2026-08", "2026-09", "2026-10"} and before["2026-09"][0] == 1

    # Nada mudou, nem a ordem das linhas importa.
    assert incremental.first_changed_month(before, fingerprints(base[::-1])) is None
    # Mês novo no fim.
    new_month = fingerprints([*base, accident(4, D(2026, 11, 2))])
    assert incremental.first_changed_month(before, new_month) == D(2026, 11, 1)
    # Correção de gravidade em setembro: é de lá em diante que o gold muda.
    corrected = fingerprints([base[0], accident(2, D(2026, 9, 7), "fatal"), base[2]])
    assert incremental.first_changed_month(before, corrected) == D(2026, 9, 1)
    # Acidente retirado de agosto.
    assert incremental.first_changed_month(before, fingerprints(base[1:])) == D(2026, 8, 1)
    # Coluna que o gold não lê pode mudar à vontade.
    other = fingerprints([accident(1, D(2026, 8, 5), cause="y"), *base[1:]])
    assert incremental.first_changed_month(before, other) is None
    # Sem estado anterior, tudo é novo.
    assert incremental.first_changed_month(None, before) == D(2026, 8, 1)
