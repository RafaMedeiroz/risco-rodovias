"""Resumo dos resultados para versionar: uma página e quatro gráficos.

``data/`` fica fora do repositório, e com ela o ``report.json`` de cada treino.
Quem abre o repositório sem rodar nada não vê número nenhum. Este módulo tira
do relatório o que cabe em uma página (``docs/resultados/README.md``), com os
gráficos ao lado, para o resultado ficar no histórico junto com o código que o
produziu.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LABELS = {
    "historico_trecho_12m": "Histórico do trecho, 12 meses",
    "historico_trecho_janela_12m": "Histórico do trecho na janela, 12 meses",
    "historico_trecho_janela_36m": "Histórico do trecho na janela, 36 meses",
    "historico_grave_trecho_36m": "Histórico de graves do trecho, 36 meses",
    "historico_grave_trecho_janela_36m": "Histórico de graves do trecho na janela, 36 meses",
    "historico_vitima_trecho_janela_36m": "Histórico com vítima na janela, 36 meses, convertido",
    "modelo_vitima_reescalado": "Modelo de acidente com vítima, convertido",
    "modelo_linear": "Regressão logística, mesmas features",
    "modelo_sem_tempo": "Modelo sem horário nem calendário",
    "modelo_sem_vizinhos": "Modelo sem os km vizinhos",
    "modelo_sem_tempo_nem_vizinhos": "Modelo sem horário, calendário nem vizinhos",
    "modelo_sem_recalibrar": "Modelo antes da recalibração",
    "modelo": "Modelo",
}
TARGET_TITLES = {"vitima": "Acidente com vítima", "grave": "Acidente grave ou fatal"}
_INK, _MUTED, _GRID = "#1a1a1a", "#5c5c5c", "#e3e3e3"
_MODEL, _REFERENCE, _BEFORE = "#257de0", "#8a8a8a", "#f47230"


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def _num(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _points(value: float) -> str:
    """Diferença em pontos percentuais, com sinal."""
    return f"{100 * value:+.1f}".replace(".", ",")


def metrics_table(report: dict[str, Any], target: str, split: str = "test") -> str:
    """Tabela em Markdown de um alvo em um período, com os intervalos quando existem."""
    section = report["targets"][target]
    intervals = section.get("intervals_test", {}) if split == "test" else {}
    header = "| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração |"
    rule = "|---|---|---|---|---|---|"
    if intervals:
        header += " Top 10%, IC 95% | Diferença para o modelo no top 10% (p.p.), IC 95% |"
        rule += "---|---|"
    lines = [header, rule]
    for name, by_split in section["metrics"].items():
        m = by_split[split]
        label = f"**{LABELS.get(name, name)}**" if name == "modelo" else LABELS.get(name, name)
        cells = [
            label,
            _num(m["avg_precision"], 4),
            _pct(m["capture_at_1"]),
            _pct(m["capture_at_5"]),
            _pct(m["capture_at_10"]),
            _num(m["calibration"], 2),
        ]
        if intervals:
            ci = intervals.get(name, {})
            top10 = ci.get("capture_at_10")
            delta = ci.get("capture_at_10_vs_modelo")
            cells.append(f"{_pct(top10[0])} a {_pct(top10[1])}" if top10 else "")
            cells.append(f"{_points(delta[0])} a {_points(delta[1])}" if delta else "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _axes(width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(colors=_MUTED, labelsize=9, length=0)
    return fig, ax


def plot_capture(report: dict[str, Any], target: str, path: Path) -> None:
    """Top 10% de cada alternativa no ano de teste, com o intervalo de 95%."""
    import matplotlib.pyplot as plt

    section = report["targets"][target]
    intervals = section.get("intervals_test", {})
    names = [n for n in section["metrics"] if n != "modelo_sem_recalibrar"][::-1]
    fig, ax = _axes(7.6, 0.42 * len(names) + 1.1)
    for row, name in enumerate(names):
        value = section["metrics"][name]["test"]["capture_at_10"]
        color = _MODEL if name == "modelo" else _REFERENCE
        if name in intervals:
            low, high = intervals[name]["capture_at_10"]
            ax.plot([100 * low, 100 * high], [row, row], color=color, linewidth=2, zorder=2)
        ax.scatter(
            [100 * value], [row], s=46, color=color, edgecolor="white", linewidth=1.5, zorder=3
        )
        ax.annotate(
            _pct(value), (100 * value, row), xytext=(0, 9), textcoords="offset points",
            ha="center", fontsize=9, color=_INK,
        )  # fmt: skip
    ax.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
    ax.tick_params(axis="y", labelsize=9, labelcolor=_INK)
    ax.xaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_xlabel(
        "Acidentes dentro dos 10% de células de maior risco (%)", color=_MUTED, fontsize=9
    )
    period = report["splits"]["test"]
    ax.set_title(
        f"{TARGET_TITLES[target]}: captura no top 10%, {period['from'][:4]}",
        loc="left", fontsize=11, color=_INK, fontweight="bold",
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(report: dict[str, Any], target: str, path: Path) -> None:
    """Previsto dividido por observado em cada décimo de risco, antes e depois de recalibrar."""
    import matplotlib.pyplot as plt

    section = report["targets"][target]
    fig, ax = _axes(7.6, 3.4)
    series = (
        ("calibration_test_raw", "antes de recalibrar", _BEFORE),
        ("calibration_test", "depois de recalibrar", _MODEL),
    )
    for key, label, color in series:
        if key not in section:
            continue
        rows = section[key]
        ratio = [r["predicted_rate"] / r["observed_rate"] for r in rows]
        bins = [r["bin"] for r in rows]
        ax.plot(bins, ratio, color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.annotate(
            _num(ratio[0], 2), (bins[0], ratio[0]), xytext=(8, 0), textcoords="offset points",
            va="center", fontsize=9, color=_INK,
        )  # fmt: skip
    ax.axhline(1.0, color=_INK, linewidth=1, linestyle=(0, (5, 4)))
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(range(1, 11))
    ax.yaxis.set_major_formatter(lambda value, _: _num(value, 1))
    ax.set_xlabel("Décimo de risco previsto (1 = células de menor risco)", color=_MUTED, fontsize=9)
    ax.set_ylabel("Previsto ÷ observado", color=_MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK, loc="upper right")
    period = report["splits"]["test"]
    ax.set_title(
        f"{TARGET_TITLES[target]}: calibração por faixa de risco, {period['from'][:4]}",
        loc="left", fontsize=11, color=_INK, fontweight="bold",
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _tuning_table(tuning: dict[str, Any], target: str, limit: int = 5) -> str:
    lines = ["| Log loss (validação) | Precisão média | Top 10% | Árvores | Configuração |"]
    lines.append("|---|---|---|---|---|")
    for trial in tuning["targets"][target][:limit]:
        params = ", ".join(f"{k}={v:g}" for k, v in trial["params"].items())
        if trial["params"] == tuning["current"]:
            params += " **(em uso)**"
        lines.append(
            f"| {_num(trial['valid_log_loss'], 6)} | {_num(trial['valid_avg_precision'], 5)} "
            f"| {_pct(trial['valid_capture_at_10'])} | {trial['best_iteration']} | {params} |"
        )
    return "\n".join(lines)


def write_summary(
    report: dict[str, Any], out_dir: Path, tuning: dict[str, Any] | None = None
) -> list[Path]:
    """Grava ``README.md`` e os gráficos em ``out_dir``. Devolve os arquivos gravados."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = report["splits"]
    replicates = report.get("bootstrap", {}).get("replicates", 0)
    text = [
        "# Resultados",
        "",
        f"Gerado por `risco report` a partir do treino de {report['generated_at'][:10]}. "
        "Não edite à mão: rode o comando de novo.",
        "",
        f"Treino de {splits['train']['from']} a {splits['train']['to']}; validação em "
        f"{splits['valid']['from'][:4]}; teste em {splits['test']['from'][:4]}; "
        f"{splits['holdout']['from']} a {splits['holdout']['to']} à parte. "
        f"{len(report.get('features', []))} features.",
        "",
    ]
    if replicates:
        text += [
            f"Intervalos de 95% por bootstrap de trechos ({replicates} réplicas): cada réplica "
            "sorteia trechos inteiros, porque as células de um mesmo trecho se parecem. A última "
            "coluna é a diferença de cada linha para o modelo, calculada réplica a réplica; se o "
            "intervalo não inclui zero, a diferença é distinguível do ruído.",
            "",
        ]
    written = []
    for target in report["targets"]:
        section = report["targets"][target]
        text += [f"## {TARGET_TITLES.get(target, target)}", ""]
        for split in ("test", "holdout"):
            period = splits[split]
            text += [
                f"### {period['from']} a {period['to']}",
                "",
                metrics_table(report, target, split),
                "",
            ]
        if "intervals_test" in section:
            name = f"captura_top10_{target}.png"
            plot_capture(report, target, out_dir / name)
            written.append(out_dir / name)
            text += [f"![Captura no top 10%]({name})", ""]
        name = f"calibracao_{target}.png"
        plot_calibration(report, target, out_dir / name)
        written.append(out_dir / name)
        text += [f"![Calibração por faixa de risco]({name})", ""]
        edge = [n for n, at_edge in section.get("baseline_at_grid_edge", {}).items() if at_edge]
        pseudo = ", ".join(
            f"{LABELS.get(n, n)}: {v:g}" for n, v in section["baseline_pseudo_counts"].items()
        )
        text += [
            f"Pseudo-contador dos baselines, escolhido na validação: {pseudo}."
            + (f" Na borda da grade: {', '.join(edge)}." if edge else " Nenhum na borda da grade."),
            "",
        ]
        if tuning is not None:
            text += [
                "Busca de hiperparâmetros (`risco tune`), as cinco melhores configurações:",
                "",
                _tuning_table(tuning, target),
                "",
            ]
    readme = out_dir / "README.md"
    readme.write_text("\n".join(text), "utf-8")
    slim = {
        "generated_at": report["generated_at"],
        "splits": report["splits"],
        "features": report.get("features", []),
        "params": report["params"],
        "targets": {
            name: {
                key: section[key]
                for key in ("metrics", "intervals_test", "calibrator", "best_iteration")
                if key in section
            }
            for name, section in report["targets"].items()
        },
    }
    numbers = out_dir / "resultados.json"
    numbers.write_text(json.dumps(slim, indent=2, ensure_ascii=False), "utf-8")
    return [readme, numbers, *written]


def prospective_table(results: list[dict[str, Any]], target: str) -> str:
    """Tabela em Markdown de um mês conferido: cada versão do modelo e os baselines."""
    lines = [
        "| | Precisão média | Top 1% | Top 5% | Top 10% | Calibração | Top 10%, IC 95% |",
        "|---|---|---|---|---|---|---|",
    ]

    def row(label: str, m: dict[str, float], ci: dict[str, list[float]]) -> str:
        low, high = ci["capture_at_10"]
        cells = [
            label,
            _num(m["avg_precision"], 4),
            _pct(m["capture_at_1"]),
            _pct(m["capture_at_5"]),
            _pct(m["capture_at_10"]),
            _num(m["calibration"], 2),
            f"{_pct(low)} a {_pct(high)}",
        ]
        return "| " + " | ".join(cells) + " |"

    # Os baselines não dependem da versão do modelo: saem uma vez, da primeira.
    first = results[0]["targets"][target]
    for name, metrics in first["metrics"].items():
        if name != "modelo":
            lines.append(row(LABELS.get(name, name), metrics, first["intervals"][name]))
    for result in results:
        section = result["targets"][target]
        label = f"**Modelo publicado em {result['published_at'][:16]} UTC**"
        lines.append(row(label, section["metrics"]["modelo"], section["intervals"]["modelo"]))
    return "\n".join(lines)


def write_prospective(results: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    """Grava a página de um mês conferido (``prospectivo_AAAA-MM.md``) e os números em JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    first = results[0]
    month = first["month"]
    partial = " **Mês incompleto: resultado parcial.**" if first["partial_month"] else ""
    text = [
        f"# Conferência prospectiva: {month}",
        "",
        "Gerado por `risco report` a partir de `risco verify`. A previsão foi publicada com "
        f"dados até {first['forecast_data_through']} e conferida com dados até "
        f"{first['verified_with_data_through']}.{partial} Nada no modelo foi ajustado depois "
        "de ver este mês.",
        "",
        f"Grade inteira do mês, sem amostragem: {_int(first['cells'])} células. "
        f"{_int(first['victim_accidents_outside_universe'])} acidentes com vítima aconteceram em "
        "trechos sem histórico, que nenhuma previsão cobria, e não entram nas métricas. "
        "Os baselines usam o retrato do mês recalculado com o arquivo novo, que traz alguns "
        "registros tardios de meses anteriores; as previsões dos modelos são as arquivadas.",
        "",
    ]
    for target in first["targets"]:
        positives = first["targets"][target]["positives"]
        text += [
            f"## {TARGET_TITLES.get(target, target)}",
            "",
            f"{_int(positives)} células com o evento.",
            "",
            prospective_table(results, target),
            "",
        ]
        for result in results:
            section = result["targets"][target]
            best = section["best_baseline"]
            if best is None:
                continue
            low, high = section["intervals"]["modelo"][f"capture_at_10_vs_{best}"]
            text += [
                f"Modelo publicado em {result['published_at'][:16]} UTC contra o melhor baseline "
                f"({LABELS.get(best, best)}), no top 10%: {_points(low)} a {_points(high)} "
                "pontos percentuais (IC 95% da diferença, pareado).",
                "",
            ]
    page = out_dir / f"prospectivo_{month}.md"
    page.write_text("\n".join(text), "utf-8")
    numbers = out_dir / f"prospectivo_{month}.json"
    numbers.write_text(json.dumps(results, indent=2, ensure_ascii=False), "utf-8")
    return [page, numbers]
