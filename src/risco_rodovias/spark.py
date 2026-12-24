"""Sessão Spark local e leitura/gravação das tabelas Delta."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from pyspark.sql import DataFrame, Row, SparkSession

from risco_rodovias.config import Settings


def spark_log_path() -> Path | None:
    """Arquivo que recebe os logs da JVM do Spark, ou ``None`` para deixá-los no terminal.

    O padrão é ``<data>/logs/spark.log``. ``RISCO_SPARK_LOGS=console`` devolve
    os logs ao terminal, o que ajuda a depurar.
    """
    if os.getenv("RISCO_SPARK_LOGS", "file").lower() == "console":
        return None
    return Settings.from_env().data_root / "logs" / "spark.log"


@contextlib.contextmanager
def output_to_file(path: Path | None) -> Iterator[None]:
    """Aponta a saída padrão e a de erro do processo para um arquivo enquanto o bloco roda.

    A JVM do Spark é um processo filho criado dentro do bloco: ela herda o
    arquivo como saída e continua escrevendo nele até terminar. É assim que a
    resolução de dependências e os avisos do Spark saem do terminal sem se
    perder. As saídas do Python voltam ao normal no fim do bloco, então os
    resultados e as exceções continuam aparecendo.
    """
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    streams = ((1, sys.stdout), (2, sys.stderr))
    for _, stream in streams:
        stream.flush()
    saved = [os.dup(fd) for fd, _ in streams]
    with path.open("ab") as log:
        for fd, _ in streams:
            os.dup2(log.fileno(), fd)
        try:
            yield
        finally:
            for (fd, stream), original in zip(streams, saved, strict=True):
                stream.flush()
                os.dup2(original, fd)
                os.close(original)


def get_spark(app_name: str = "risco-rodovias", *, delta: bool = True) -> SparkSession:
    """Devolve a sessão ativa, se houver, ou cria uma sessão local.

    O fuso da sessão é UTC para que as colunas de auditoria (``_ingested_at``)
    não dependam da máquina. A hora do acidente não passa por fuso: é gravada
    como TIMESTAMP_NTZ.
    """
    active = SparkSession.getActiveSession()
    if active is not None:
        return active

    # Os workers Python precisam do mesmo interpretador do driver (LightGBM,
    # pandas). Quem decide isso no PySpark é esta variável de ambiente, lida
    # quando o contexto é criado; ``spark.pyspark.python`` só vale no
    # spark-submit. Sem ela o worker usa o ``python3`` do PATH, que pode ser
    # outro quando o comando não roda por ``uv run``.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    builder = (
        # O segundo número é quantas vezes uma tarefa pode falhar antes de o
        # job ser abortado. O padrão do modo local é 1 (nenhuma nova tentativa),
        # e uma falha passageira do sistema, como o macOS ficar sem buffer de
        # rede entre a JVM e o Python durante a pontuação, derrubava o pipeline.
        SparkSession.builder.master(os.getenv("SPARK_MASTER", "local[*,3]"))
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        # Mesmo modo do Databricks: conversão inválida é erro, não nulo. Os
        # testes usam esta mesma função, então pipeline e testes rodam iguais.
        .config("spark.sql.ansi.enabled", "true")
        .config("spark.sql.shuffle.partitions", os.getenv("RISCO_SHUFFLE_PARTITIONS", "8"))
        .config("spark.driver.memory", os.getenv("RISCO_DRIVER_MEMORY", "6g"))
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.ui.enabled", os.getenv("RISCO_SPARK_UI", "true"))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        # O treino traz a tabela de modelagem para o pandas; local não há por
        # que limitar o resultado abaixo da memória do driver.
        .config("spark.driver.maxResultSize", "0")
    )
    if delta:
        from delta import configure_spark_with_delta_pip

        builder = builder.config(
            "spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension"
        ).config(
            "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"
        )
        builder = configure_spark_with_delta_pip(builder)

    log_path = spark_log_path()
    try:
        with output_to_file(log_path):
            spark = builder.getOrCreate()
            spark.sparkContext.setLogLevel("WARN")
    except Exception as exc:
        if log_path is None:
            raise
        # O motivo (Java ausente, falta de memória, jar que não baixou) foi
        # para o arquivo junto com o resto da saída da JVM.
        raise RuntimeError(f"O Spark não iniciou. O motivo está em {log_path}") from exc
    return spark


def one_row(df: DataFrame) -> Row:
    """A linha de uma agregação. Erro claro, em vez de ``None``, se não vier nenhuma."""
    row = df.first()
    if row is None:
        raise ValueError("A consulta não devolveu nenhuma linha.")
    return row


def table_exists(settings: Settings, layer: str, name: str) -> bool:
    return (settings.table_path(layer, name) / "_delta_log").is_dir()


def write_table(
    df: DataFrame,
    settings: Settings,
    layer: str,
    name: str,
    *,
    partition_by: list[str] | None = None,
    replace_where: str | None = None,
) -> None:
    """Grava uma tabela Delta, inteira ou só uma fatia.

    Sem ``replace_where`` a tabela é sobrescrita por completo. Com ele, só as
    linhas que casam com a condição são trocadas pelas de ``df``, em uma
    transação: é a carga incremental (ver ``incremental.py``). O Delta recusa a
    gravação se ``df`` trouxer linha fora da condição.

    Tabela particionada é reorganizada pela coluna de partição antes de gravar,
    para cada partição sair em um arquivo só. Sem isso cada tarefa do Spark
    grava um pedaço de cada partição: eram 856 arquivos de 1 MB na tabela de
    retratos mensais.
    """
    if partition_by:
        df = df.repartition(*partition_by)
    writer = df.write.format("delta").mode("overwrite")
    if replace_where and table_exists(settings, layer, name):
        writer = writer.option("replaceWhere", replace_where)
    else:
        writer = writer.option("overwriteSchema", "true")
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    writer.save(str(settings.table_path(layer, name)))


def compact_table(spark: SparkSession, settings: Settings, layer: str, name: str) -> int:
    """Junta arquivos pequenos (``OPTIMIZE``) e devolve quantos foram removidos.

    Cargas incrementais repetidas acumulam arquivos pequenos nas partições
    recentes; a compactação os funde sem mudar o conteúdo da tabela.
    """
    from delta.tables import DeltaTable

    table = DeltaTable.forPath(spark, str(settings.table_path(layer, name)))
    metrics = one_row(table.optimize().executeCompaction())["metrics"]
    return int(metrics["numFilesRemoved"])


def read_table(spark: SparkSession, settings: Settings, layer: str, name: str) -> DataFrame:
    return spark.read.format("delta").load(str(settings.table_path(layer, name)))
