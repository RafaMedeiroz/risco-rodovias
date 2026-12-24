from __future__ import annotations

import json

from risco_rodovias import summary


def test_summary_writes_a_page_with_tables_charts_and_the_numbers_behind_them(report, tmp_path):
    result, _ = report

    def trial(leaves: int, l2: float, loss: float) -> dict:
        return {
            "params": {"num_leaves": leaves, "lambda_l2": l2},
            "best_iteration": 100,
            "valid_log_loss": loss,
            "valid_avg_precision": 0.01,
            "valid_capture_at_10": 0.6,
        }

    tuning = {
        "current": {"num_leaves": 63, "lambda_l2": 10.0},
        "targets": {
            name: [trial(31, 1.0, 0.0051), trial(63, 10.0, 0.0052)] for name in result["targets"]
        },
    }

    written = summary.write_summary(result, tmp_path / "resultados", tuning)

    names = sorted(p.name for p in written)
    assert names == [
        "README.md",
        "calibracao_grave.png",
        "calibracao_vitima.png",
        "captura_top10_grave.png",
        "captura_top10_vitima.png",
        "resultados.json",
    ]
    assert all(p.stat().st_size > 1000 for p in written if p.suffix == ".png")
    page = (tmp_path / "resultados" / "README.md").read_text("utf-8")
    assert "## Acidente com vítima" in page and "## Acidente grave ou fatal" in page
    assert "| **Modelo** |" in page and "Regressão logística, mesmas features" in page
    assert "Diferença para o modelo no top 10%" in page  # intervalos pareados
    assert "![Captura no top 10%](captura_top10_vitima.png)" in page
    assert "num_leaves=63, lambda_l2=10 **(em uso)**" in page
    # O número da tabela é o do relatório, com vírgula decimal.
    top10 = result["targets"]["vitima"]["metrics"]["modelo"]["test"]["capture_at_10"]
    assert f"{100 * top10:.1f}%".replace(".", ",") in page
    slim = json.loads((tmp_path / "resultados" / "resultados.json").read_text("utf-8"))
    assert slim["targets"]["grave"]["metrics"] == result["targets"]["grave"]["metrics"]
    assert "feature_importance" not in slim["targets"]["grave"]


def test_metrics_table_without_intervals_has_only_the_metric_columns(report):
    result, _ = report
    table = summary.metrics_table(result, "vitima", "holdout")
    assert "IC 95%" not in table
    assert table.splitlines()[0].count("|") == 7
