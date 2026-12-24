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
    from risco_rodovias.ingest import ingest_year, load_sources

    sources = load_sources()
    years = _parse_years(args.years) if args.years else sorted(sources.files)
    for year in years:
        result = ingest_year(year, settings.landing_dir, sources)
        size_mb = result.manifest.zip_bytes / 1e6
        print(f"{year}: {result.status} ({size_mb:.1f} MB, {', '.join(result.manifest.csv_files)})")


def cmd_bronze(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.bronze import build_bronze
    from risco_rodovias.spark import get_spark, read_table, write_table

    spark = get_spark()
    ingested_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    bronze = build_bronze(spark, settings.landing_dir, ingested_at)
    write_table(bronze, settings, "bronze", "accidents_raw", partition_by=["_source_year"])
    counts = read_table(spark, settings, "bronze", "accidents_raw").groupBy("_source_year").count()
    for row in counts.orderBy("_source_year").collect():
        print(f"bronze {row['_source_year']}: {row['count']:,} linhas")


def cmd_silver(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.silver import build_silver
    from risco_rodovias.spark import get_spark, read_table, write_table

    spark = get_spark()
    accidents, quarantine = build_silver(read_table(spark, settings, "bronze", "accidents_raw"))
    write_table(accidents, settings, "silver", "accidents")
    write_table(quarantine, settings, "silver", "accidents_quarantine")
    n_ok = read_table(spark, settings, "silver", "accidents").count()
    n_bad = read_table(spark, settings, "silver", "accidents_quarantine").count()
    print(f"silver: {n_ok:,} acidentes válidos, {n_bad:,} em quarentena")


def cmd_gold(args: argparse.Namespace, settings: Settings) -> None:
    from pyspark.sql import functions as F

    from risco_rodovias import gold
    from risco_rodovias.spark import get_spark, read_table, write_table

    spark = get_spark()
    accidents = read_table(spark, settings, "silver", "accidents")

    write_table(gold.build_segments(accidents), settings, "gold", "segments")
    write_table(
        gold.build_segment_month_features(accidents),
        settings,
        "gold",
        "segment_month_features",
        partition_by=["ref_month"],
    )
    segments = read_table(spark, settings, "gold", "segments")
    features = read_table(spark, settings, "gold", "segment_month_features")

    first, last = features.agg(F.min("ref_month"), F.last_day(F.max("ref_month"))).first()
    write_table(gold.build_calendar(spark, first, last), settings, "gold", "calendar")
    calendar = read_table(spark, settings, "gold", "calendar")

    cells = gold.build_cells(accidents, features, segments, calendar)
    write_table(cells, settings, "gold", "cells", partition_by=["split"])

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
    print(f"\n{split}: {period['from']} a {period['to']}")
    print(f"{'':<36}{'AP':>9}{'skill':>8}{'top1%':>8}{'top5%':>8}{'top10%':>8}{'calib':>8}")
    for name, by_split in report["targets"][target]["metrics"].items():
        m = by_split[split]
        print(
            f"{name:<36}{m['avg_precision']:>9.5f}{m['skill']:>8.3f}{m['capture_at_1']:>8.1%}"
            f"{m['capture_at_5']:>8.1%}{m['capture_at_10']:>8.1%}{m['calibration']:>8.2f}"
        )


def cmd_train(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.spark import get_spark
    from risco_rodovias.training import EVAL_SPLITS, log_to_mlflow, run_training

    report = run_training(get_spark(), settings)
    for target, section in report["targets"].items():
        print(f"\n=== alvo: {section['description']} ===")
        for split in EVAL_SPLITS:
            _print_metrics(report, target, split)
        print("\nfeatures mais importantes (participação no ganho):")
        for name, share in list(section["feature_importance"].items())[:8]:
            print(f"  {name:<30}{share:>7.1%}")
    if not args.no_mlflow:
        print(f"\nMLflow run: {log_to_mlflow(report, settings)}")


def cmd_score(args: argparse.Namespace, settings: Settings) -> None:
    from risco_rodovias.spark import get_spark, read_table
    from risco_rodovias.training import run_scoring

    spark = get_spark()
    ref_month = run_scoring(spark, settings)
    n = read_table(spark, settings, "gold", "risk_scores").count()
    print(f"score: {n:,} células pontuadas para {ref_month:%Y-%m}")


def cmd_corridors(args: argparse.Namespace, settings: Settings) -> None:
    from pyspark.sql import functions as F

    from risco_rodovias import corridors
    from risco_rodovias.spark import get_spark, read_table, write_table

    spark = get_spark()
    accidents = read_table(spark, settings, "silver", "accidents")
    scores = read_table(spark, settings, "gold", "risk_scores")
    ref_month = scores.agg(F.min("date")).first()[0]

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
    step_args = argparse.Namespace(years=None, no_mlflow=args.no_mlflow, out=None)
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
    "bronze": cmd_bronze,
    "silver": cmd_silver,
    "gold": cmd_gold,
    "train": cmd_train,
    "score": cmd_score,
    "corridors": cmd_corridors,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="risco", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="roda o pipeline inteiro, da ingestão ao mapa")
    run.add_argument(
        "--skip-ingest",
        action="store_true",
        help="usa os arquivos já baixados (não precisa de internet)",
    )
    run.add_argument("--no-mlflow", action="store_true", help="não registra a rodada no MLflow")
    ingest = sub.add_parser("ingest", help="baixa os arquivos da PRF para a landing")
    ingest.add_argument("--years", help='ex.: "2017-2026" ou "2024,2025". Padrão: todos.')
    sub.add_parser("bronze", help="landing -> bronze.accidents_raw")
    sub.add_parser("silver", help="bronze -> silver.accidents e silver.accidents_quarantine")
    sub.add_parser("gold", help="silver -> trechos, retratos mensais, calendário e células")
    train = sub.add_parser("train", help="treina, compara com os baselines e grava o modelo")
    train.add_argument("--no-mlflow", action="store_true", help="não registra a rodada no MLflow")
    sub.add_parser("score", help="pontua o mês seguinte ao fim dos dados -> gold.risk_scores")
    sub.add_parser("corridors", help="acidentes e previsão -> tabelas por corredor (rodovia)")
    map_cmd = sub.add_parser("map", help="tabelas de corredor -> mapa em HTML")
    map_cmd.add_argument(
        "--out", help="caminho do HTML. Padrão: reports/mapa_corredores_AAAA-MM.html"
    )

    args = parser.parse_args(argv)
    COMMANDS[args.command](args, Settings.from_env())


if __name__ == "__main__":
    main()
