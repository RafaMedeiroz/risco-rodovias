"""Linha de comando do pipeline: ``risco <etapa>``."""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

from risco_rodovias.config import Settings


def _parse_years(text: str) -> list[int]:
    """``"2017-2019,2024"`` -> ``[2017, 2018, 2019, 2024]``."""
    years: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            start, end = part.split("-", 1)
            years.update(range(int(start), int(end) + 1))
        else:
            years.add(int(part))
    return sorted(years)


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.discovery import current_sources
    from risco_rodovias.ingest import ingest_year, load_sources

    sources, warning = current_sources(load_sources())
    if warning:
        print(f"aviso: {warning}")
    years = _parse_years(args.years) if args.years else sorted(sources.files)
    for year in years:
        result = ingest_year(year, settings.landing_dir, sources)
        size_mb = result.manifest.zip_bytes / 1e6
        print(f"{year}: {result.status} ({size_mb:.1f} MB, {', '.join(result.manifest.csv_files)})")


def cmd_collect(args: argparse.Namespace, settings: Settings) -> None:
    from pathlib import Path

    from risco_rodovias.collect import collect

    collection = collect(settings.landing_dir, Path(args.state), Path(args.out))
    for year, name in collection.changed.items():
        print(f"collect {year}: arquivo novo ({name})")
    if collection.unchanged:
        print(f"collect: sem mudança em {', '.join(map(str, collection.unchanged))}")
    for warning in collection.warnings:
        print(f"aviso: {warning}")


def cmd_bronze(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias import incremental
    from risco_rodovias.bronze import build_bronze
    from risco_rodovias.spark import get_spark, read_table, table_exists, write_table

    spark = get_spark()
    hashes = incremental.landing_hashes(settings.landing_dir)
    exists = table_exists(settings, "bronze", "accidents_raw")
    previous = incremental.load_state(settings, "bronze") if exists and not args.full else None
    years = incremental.changed_years(previous, hashes)
    if years:
        ingested_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        partial = previous is not None
        write_table(
            build_bronze(spark, settings.landing_dir, ingested_at, years if partial else None),
            settings,
            "bronze",
            "accidents_raw",
            partition_by=["_source_year"],
            replace_where=f"_source_year IN ({', '.join(map(str, years))})" if partial else None,
        )
        incremental.save_state(settings, "bronze", hashes)
        loaded = ", ".join(map(str, years)) if partial else "todos os anos"
        print(f"bronze: carregado {loaded}")
    else:
        print("bronze: nenhum arquivo novo ou alterado na landing")
    counts = read_table(spark, settings, "bronze", "accidents_raw").groupBy("_source_year").count()
    for row in counts.orderBy("_source_year").collect():
        print(f"bronze {row['_source_year']}: {row['count']:,} linhas")


def cmd_silver(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias import quality
    from risco_rodovias.silver import build_silver
    from risco_rodovias.spark import get_spark, read_table, write_table

    spark = get_spark()
    accidents, quarantine = build_silver(read_table(spark, settings, "bronze", "accidents_raw"))
    accidents, quarantine = accidents.cache(), quarantine.cache()
    # As regras rodam antes de gravar: lote reprovado não substitui o anterior.
    checks = quality.silver_checks(accidents, quarantine)
    n_ok, n_bad = accidents.count(), quarantine.count()
    print(f"silver: {n_ok:,} acidentes válidos, {n_bad:,} em quarentena")
    worst = max((c for c in checks if c.rule == "quarentena"), key=lambda c: c.value)
    print(
        f"silver: {len(checks)} regras de qualidade; pior quarentena {worst.value:.2%} "
        f"em {worst.scope} (limite {worst.limit:.0%})"
    )
    quality.enforce(checks)
    write_table(accidents, settings, "silver", "accidents")
    write_table(quarantine, settings, "silver", "accidents_quarantine")


def cmd_gold(args: argparse.Namespace, settings: Settings) -> None:
    from pyspark.sql import functions as F

    from risco_rodovias import gold, incremental
    from risco_rodovias.spark import (
        compact_table,
        get_spark,
        one_row,
        read_table,
        table_exists,
        write_table,
    )

    spark = get_spark()
    accidents = read_table(spark, settings, "silver", "accidents")
    features = gold.build_segment_month_features(accidents)

    # Incremental: o retrato do mês M só depende de acidentes anteriores a M,
    # então nada antes do primeiro mês que mudou precisa ser regravado.
    months = incremental.month_fingerprints(accidents)
    state = {
        "months": months,
        "feature_columns": features.columns,
        "cell_features": list(gold.FEATURES),
    }
    tables = ("segment_month_features", "cells")
    previous = incremental.load_state(settings, "gold") or {}
    # Só dá para ser incremental se as tabelas existem e têm as colunas de hoje.
    comparable = (
        not args.full
        and all(table_exists(settings, "gold", name) for name in tables)
        and previous.get("feature_columns") == features.columns
        and previous.get("cell_features") == list(gold.FEATURES)
    )
    since = incremental.first_changed_month(previous["months"], months) if comparable else None
    if comparable and since is None:
        print("gold: os acidentes não mudaram desde a última carga; nada a regravar")
    else:
        write_table(gold.build_segments(accidents), settings, "gold", "segments")
        write_table(
            features.where(F.col("ref_month") > F.lit(since)) if since else features,
            settings,
            "gold",
            "segment_month_features",
            partition_by=["ref_month"],
            replace_where=f"ref_month > '{since}'" if since else None,
        )
        features = read_table(spark, settings, "gold", "segment_month_features")
        first, last = one_row(features.agg(F.min("ref_month"), F.last_day(F.max("ref_month"))))
        write_table(gold.build_calendar(spark, first, last), settings, "gold", "calendar")
        calendar = read_table(spark, settings, "gold", "calendar")
        write_table(
            gold.build_cells(accidents, features, calendar, since=since),
            settings,
            "gold",
            "cells",
            partition_by=["ref_month"],
            replace_where=f"ref_month >= '{since}'" if since else None,
        )
        if since:
            removed = sum(compact_table(spark, settings, "gold", name) for name in tables)
            print(f"gold: incremental a partir de {since:%Y-%m}; {removed} arquivos compactados")
        incremental.save_state(settings, "gold", state)

    segments = read_table(spark, settings, "gold", "segments")
    features = read_table(spark, settings, "gold", "segment_month_features")
    print(f"gold: {segments.count():,} trechos, {features.count():,} retratos trecho-mês")
    summary = (
        read_table(spark, settings, "gold", "cells")
        .groupBy("split")
        .agg(
            F.count("*").alias("linhas"),
            F.sum("y").alias("positivos"),
            F.sum("weight").alias("celulas"),
            F.min("date").alias("de"),
            F.max("date").alias("ate"),
        )
        .orderBy("de")
    )
    for r in summary.collect():
        rate = r["positivos"] / r["celulas"]
        print(
            f"gold cells {r['split']:<8} {r['de']} a {r['ate']}: {r['linhas']:>10,} linhas, "
            f"{r['positivos']:>7,} positivos, {r['celulas']:>13,.0f} células ({rate:.4%})"
        )


def _print_metrics(report: dict, target: str, split: str) -> None:
    period = report["splits"][split]
    section = report["targets"][target]
    intervals = section.get("intervals_test", {}) if split == "test" else {}
    print(f"\n{split}: {period['from']} a {period['to']}")
    header = f"{'':<36}{'AP':>9}{'skill':>8}{'top1%':>8}{'top5%':>8}{'top10%':>8}{'calib':>8}"
    print(header + ("   top10% IC 95%" if intervals else ""))
    for name, by_split in section["metrics"].items():
        m = by_split[split]
        line = (
            f"{name:<36}{m['avg_precision']:>9.5f}{m['skill']:>8.3f}{m['capture_at_1']:>8.1%}"
            f"{m['capture_at_5']:>8.1%}{m['capture_at_10']:>8.1%}{m['calibration']:>8.2f}"
        )
        if name in intervals:
            low, high = intervals[name]["capture_at_10"]
            line += f"   {low:.1%} a {high:.1%}"
        print(line)


def cmd_train(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.spark import get_spark
    from risco_rodovias.training import EVAL_SPLITS, log_to_mlflow, run_training

    report = run_training(get_spark(), settings, diagnostics=not args.fast)
    for target, section in report["targets"].items():
        print(f"\n=== alvo: {section['description']} ===")
        for split in EVAL_SPLITS:
            _print_metrics(report, target, split)
        print("\nfeatures mais importantes (participação no ganho):")
        for name, share in list(section["feature_importance"].items())[:8]:
            print(f"  {name:<30}{share:>7.1%}")
    if not args.no_mlflow:
        print(f"\nMLflow run: {log_to_mlflow(report, settings)}")


def cmd_tune(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.spark import get_spark
    from risco_rodovias.training import run_tuning

    result = run_tuning(get_spark(), settings, trials=args.trials)
    for target, trials in result["targets"].items():
        print(f"\n=== busca de hiperparâmetros: {target} ({len(trials)} configurações) ===")
        print(f"{'log loss':>11}{'AP':>10}{'top10%':>8}{'árvores':>9}  parâmetros")
        for trial in trials:
            mark = "  (atual)" if trial["params"] == result["current"] else ""
            print(
                f"{trial['valid_log_loss']:>11.6f}{trial['valid_avg_precision']:>10.5f}"
                f"{trial['valid_capture_at_10']:>8.1%}{trial['best_iteration']:>9}  "
                f"{trial['params']}{mark}"
            )


def cmd_report(args: argparse.Namespace, settings: Settings) -> None:
    import json
    from pathlib import Path

    from risco_rodovias import summary

    models = settings.data_root / "models"
    report = json.loads((models / "report.json").read_text("utf-8"))
    tuning_path = models / "tuning.json"
    tuning = json.loads(tuning_path.read_text("utf-8")) if tuning_path.exists() else None
    written = summary.write_summary(report, Path(args.out), tuning)
    # Uma página por mês conferido, com todas as versões de modelo arquivadas para ele.
    by_month: dict[str, list[dict]] = {}
    for path in sorted((models / "prospective").glob("*.json")):
        result = json.loads(path.read_text("utf-8"))
        by_month.setdefault(result["month"], []).append(result)
    for results in by_month.values():
        results.sort(key=lambda r: r["published_at"])
        written += summary.write_prospective(results, Path(args.out))
    for path in written:
        print(f"report: {path}")


def cmd_score(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.spark import get_spark, read_table
    from risco_rodovias.training import run_scoring

    spark = get_spark()
    ref_month = run_scoring(spark, settings)
    n = read_table(spark, settings, "gold", "risk_scores").count()
    print(f"score: {n:,} células pontuadas para {ref_month:%Y-%m}; previsão arquivada")


def cmd_verify(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias import prospective
    from risco_rodovias.spark import get_spark

    month = datetime.strptime(args.month, "%Y-%m").date() if args.month else None
    try:
        results = prospective.verify(get_spark(), settings, month, args.allow_partial)
    except prospective.ForecastNotVerifiable as reason:
        raise SystemExit(f"verify: {reason}") from None
    for result in results:
        print(
            f"\n=== previsão de {result['month']}, modelo {result['model_version']} ===\n"
            f"publicada em {result['published_at']} com dados até "
            f"{result['forecast_data_through']}; conferida com dados até "
            f"{result['verified_with_data_through']}\n"
            f"{result['cells']:,} células; {result['victim_accidents_outside_universe']:,} "
            "acidentes com vítima em trechos sem histórico (fora do alcance)"
        )
        for target, section in result["targets"].items():
            print(f"\nalvo {target}: {section['positives']:,} células com acidente")
            print(
                f"{'':<36}{'AP':>9}{'top1%':>8}{'top5%':>8}{'top10%':>8}{'calib':>8}"
                "   top10% IC 95%"
            )
            for name, m in section["metrics"].items():
                low, high = section["intervals"][name]["capture_at_10"]
                print(
                    f"{name:<36}{m['avg_precision']:>9.5f}{m['capture_at_1']:>8.1%}"
                    f"{m['capture_at_5']:>8.1%}{m['capture_at_10']:>8.1%}{m['calibration']:>8.2f}"
                    f"   {low:.1%} a {high:.1%}"
                )


def cmd_corridors(args: argparse.Namespace, settings: Settings) -> None:
    from pyspark.sql import functions as F

    from risco_rodovias import corridors
    from risco_rodovias.spark import get_spark, one_row, read_table, write_table

    spark = get_spark()
    accidents = read_table(spark, settings, "silver", "accidents")
    scores = read_table(spark, settings, "gold", "risk_scores")
    ref_month = one_row(scores.agg(F.min("date")))[0]

    history = corridors.build_km_history(accidents, ref_month)
    per_km = corridors.build_corridor_km(history, corridors.expected_by_segment(scores))
    write_table(per_km.withColumn("ref_month", F.lit(ref_month)), settings, "gold", "corridor_km")
    per_km = read_table(spark, settings, "gold", "corridor_km")
    summary = corridors.build_corridors(per_km).withColumn("ref_month", F.lit(ref_month))
    write_table(summary, settings, "gold", "corridors")
    matrix = corridors.build_corridor_time_matrix(accidents, scores, ref_month)
    write_table(
        matrix.withColumn("ref_month", F.lit(ref_month)), settings, "gold", "corridor_time_matrix"
    )

    summary = read_table(spark, settings, "gold", "corridors")
    by_level = {r["level"]: r["count"] for r in summary.groupBy("level").count().collect()}
    patterns = summary.where("level = 'uf'").groupBy("pattern").count().collect()
    print(
        f"corridors: {by_level.get('uf', 0)} corredores (rodovia por UF) e "
        f"{by_level.get('br', 0)} rodovias, {per_km.count():,} km, retrato de {ref_month:%Y-%m}"
    )
    print("corridors: " + ", ".join(f"{r['pattern']} {r['count']}" for r in sorted(patterns)))


def cmd_map(args: argparse.Namespace, settings: Settings) -> None:
    from pathlib import Path

    from risco_rodovias import risk_map
    from risco_rodovias.spark import get_spark, read_table

    spark = get_spark()
    corridors = read_table(spark, settings, "gold", "corridors").toPandas()
    ref_month = corridors["ref_month"].iloc[0]
    payload = risk_map.build_payload(
        read_table(spark, settings, "gold", "corridor_km").toPandas(),
        corridors,
        read_table(spark, settings, "gold", "corridor_time_matrix").toPandas(),
        ref_month,
    )
    out = Path(args.out or f"reports/mapa_corredores_{ref_month:%Y-%m}.html")
    n = risk_map.write_map(payload, out)
    print(f"map: {n} corredores em {out} ({out.stat().st_size / 1e6:.1f} MB)")


PIPELINE = ("ingest", "bronze", "silver", "gold", "train", "score", "corridors", "map")


def cmd_run(args: argparse.Namespace, settings: Settings) -> None:
    """Roda o pipeline inteiro, na ordem, mostrando o tempo de cada etapa."""
    steps = [step for step in PIPELINE if not (step == "ingest" and args.skip_ingest)]
    step_args = argparse.Namespace(
        years=None, no_mlflow=args.no_mlflow, out=None, full=args.full, fast=args.fast
    )
    started = time.perf_counter()
    for number, step in enumerate(steps, start=1):
        print(f"\n[{number}/{len(steps)}] {step}", flush=True)
        step_started = time.perf_counter()
        COMMANDS[step](step_args, settings)
        print(f"    {step} concluído em {time.perf_counter() - step_started:.0f}s", flush=True)
    print(f"\npipeline concluído em {(time.perf_counter() - started) / 60:.1f} min")


COMMANDS = {
    "run": cmd_run,
    "map": cmd_map,
    "ingest": cmd_ingest,
    "collect": cmd_collect,
    "bronze": cmd_bronze,
    "silver": cmd_silver,
    "gold": cmd_gold,
    "train": cmd_train,
    "score": cmd_score,
    "corridors": cmd_corridors,
    "tune": cmd_tune,
    "report": cmd_report,
    "verify": cmd_verify,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="risco", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def full_flag(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--full",
            action="store_true",
            help="recarrega tudo, em vez de só o que mudou desde a última carga",
        )

    def train_flags(command: argparse.ArgumentParser) -> None:
        command.add_argument("--no-mlflow", action="store_true", help="não registra no MLflow")
        command.add_argument(
            "--fast",
            action="store_true",
            help="pula ablações, modelo linear e intervalos de confiança",
        )

    run = sub.add_parser("run", help="roda o pipeline inteiro, da ingestão ao mapa")
    run.add_argument(
        "--skip-ingest",
        action="store_true",
        help="usa os arquivos já baixados (não precisa de internet)",
    )
    full_flag(run)
    train_flags(run)
    ingest = sub.add_parser("ingest", help="baixa os arquivos da PRF para a landing")
    ingest.add_argument("--years", help='ex.: "2017-2026" ou "2024,2025". Padrão: todos.')
    collect = sub.add_parser(
        "collect", help="coleta agendada: baixa tudo e separa só o que mudou desde a última"
    )
    collect.add_argument("--state", required=True, help="manifesto.json da coleta anterior")
    collect.add_argument("--out", required=True, help="pasta de saída (manifesto, zips, avisos)")
    full_flag(sub.add_parser("bronze", help="landing -> bronze.accidents_raw (só anos alterados)"))
    sub.add_parser(
        "silver", help="bronze -> silver.accidents e quarentena, com regras de qualidade"
    )
    full_flag(
        sub.add_parser("gold", help="silver -> trechos, retratos mensais, calendário e células")
    )
    train_flags(sub.add_parser("train", help="treina, compara com os baselines e grava o modelo"))
    tune = sub.add_parser("tune", help="busca de hiperparâmetros, julgada na validação")
    tune.add_argument("--trials", type=int, default=8, help="configurações a testar. Padrão: 8.")
    sub.add_parser("score", help="pontua o mês seguinte ao fim dos dados e arquiva a previsão")
    sub.add_parser("corridors", help="acidentes e previsão -> tabelas por corredor (rodovia)")
    map_cmd = sub.add_parser("map", help="tabelas de corredor -> mapa em HTML")
    map_cmd.add_argument(
        "--out", help="caminho do HTML. Padrão: reports/mapa_corredores_AAAA-MM.html"
    )
    report = sub.add_parser(
        "report", help="resumo versionável do último treino (tabela e gráficos)"
    )
    report.add_argument("--out", default="docs/resultados", help="pasta de saída")
    verify = sub.add_parser("verify", help="confere a previsão arquivada com o que aconteceu")
    verify.add_argument("--month", help="AAAA-MM. Padrão: o mês arquivado mais antigo já coberto.")
    verify.add_argument(
        "--allow-partial", action="store_true", help="confere mesmo com o mês incompleto"
    )

    args = parser.parse_args(argv)
    COMMANDS[args.command](args, Settings.from_env())


if __name__ == "__main__":
    main()
