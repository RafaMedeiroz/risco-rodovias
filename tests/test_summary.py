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


def test_prospective_page_puts_every_archived_model_next_to_the_baselines(tmp_path):
    def metrics(top10: float) -> dict:
        return {"avg_precision": 0.01, "capture_at_1": 0.2, "capture_at_5": 0.45,
                "capture_at_10": top10, "calibration": 1.02}  # fmt: skip

    def result(published: str, top10: float) -> dict:
        ci = {"capture_at_10": [top10 - 0.02, top10 + 0.02]}
        return {
            "month": "2026-11",
            "published_at": published,
            "forecast_data_through": "2026-10-31",
            "verified_with_data_through": "2026-11-30",
            "partial_month": False,
            "cells": 6307200,
            "victim_accidents_outside_universe": 123,
            "targets": {
                "vitima": {
                    "positives": 5000,
                    "best_baseline": "historico_trecho_12m",
                    "metrics": {"modelo": metrics(top10), "historico_trecho_12m": metrics(0.54)},
                    "intervals": {
                        "modelo": {**ci, "capture_at_10_vs_historico_trecho_12m": [0.03, 0.06]},
                        "historico_trecho_12m": {"capture_at_10": [0.52, 0.56]},
                    },
                }
            },
        }

    results = [result("2026-12-24 12:01:19", 0.58), result("2026-12-24 18:42:29", 0.59)]
    page, numbers = summary.write_prospective(results, tmp_path)

    text = page.read_text("utf-8")
    assert page.name == "prospectivo_2026-11.md" and "6.307.200 células" in text
    assert text.count("| Histórico do trecho, 12 meses |") == 1  # o baseline sai uma vez
    assert "| **Modelo publicado em 2026-12-24 12:01 UTC** | 0,0100 | 20,0% | 45,0% | 58,0%" in text
    assert "| **Modelo publicado em 2026-12-24 18:42 UTC** |" in text
    assert "+3,0 a +6,0 pontos percentuais" in text and "resultado parcial" not in text
    assert json.loads(numbers.read_text("utf-8")) == results
