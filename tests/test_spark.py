from __future__ import annotations

import subprocess
import sys

import pytest

from risco_rodovias.spark import output_to_file, spark_log_path


def child(stream: str, text: str) -> None:
    """Processo filho que escreve em uma das saídas, como a JVM do Spark faz."""
    subprocess.run([sys.executable, "-c", f"import sys; sys.{stream}.write({text!r})"], check=True)


def test_child_started_inside_the_block_writes_both_outputs_to_the_file(tmp_path, capfd):
    log = tmp_path / "logs" / "spark.log"
    with output_to_file(log):
        child("stdout", "ivy;")
        child("stderr", "aviso;")
    # Depois do bloco, as duas saídas voltam para o terminal.
    child("stdout", "resultado")
    child("stderr", "erro")

    assert log.read_text() == "ivy;aviso;"
    captured = capfd.readouterr()
    assert (captured.out, captured.err) == ("resultado", "erro")


def test_log_file_is_appended_not_overwritten(tmp_path):
    log = tmp_path / "spark.log"
    for _ in range(2):
        with output_to_file(log):
            child("stderr", "x")
    assert log.read_text() == "xx"


def test_outputs_are_restored_even_when_the_block_fails(tmp_path, capfd):
    with pytest.raises(RuntimeError), output_to_file(tmp_path / "spark.log"):
        raise RuntimeError("falhou")
    child("stdout", "ainda aqui")
    assert capfd.readouterr().out == "ainda aqui"


def test_logs_can_be_kept_on_the_console(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("RISCO_DATA_ROOT", str(tmp_path))
    assert spark_log_path() == tmp_path / "logs" / "spark.log"

    monkeypatch.setenv("RISCO_SPARK_LOGS", "console")
    assert spark_log_path() is None
    with output_to_file(None):
        child("stderr", "aviso")
    assert capfd.readouterr().err == "aviso"


def test_session_is_the_pipeline_one_with_ansi_delta_and_the_driver_python(spark):
    import os

    from risco_rodovias.spark import get_spark

    assert get_spark() is spark  # a sessão ativa é reaproveitada
    assert spark.conf.get("spark.sql.ansi.enabled") == "true"
    assert spark.conf.get("spark.sql.session.timeZone") == "UTC"
    assert "DeltaSparkSessionExtension" in spark.conf.get("spark.sql.extensions")
    # Os workers Python rodam no interpretador do driver, com ou sem .venv no PATH.
    assert os.environ["PYSPARK_PYTHON"] == sys.executable
    versions = spark.sparkContext.parallelize([0], 1).map(lambda _: sys.version_info[:2]).collect()
    assert versions == [sys.version_info[:2]]
    # ANSI: conversão inválida é erro, não nulo silencioso.
    with pytest.raises(Exception, match="CAST_INVALID_INPUT"):
        spark.sql("select cast('abc' as int)").collect()


def test_delta_round_trip_and_partition_replacement(spark, tmp_path):
    from risco_rodovias.config import Settings
    from risco_rodovias.spark import compact_table, read_table, table_exists, write_table

    settings = Settings(data_root=tmp_path)
    schema = "month string, key int, value double"
    first = spark.createDataFrame(
        [("2026-09", k, 1.0) for k in range(40)] + [("2026-10", k, 1.0) for k in range(40)], schema
    )

    assert not table_exists(settings, "gold", "t")
    write_table(first, settings, "gold", "t", partition_by=["month"], replace_where="month = 'x'")
    assert table_exists(settings, "gold", "t")
    table = read_table(spark, settings, "gold", "t")
    assert table.count() == 80 and table.schema["value"].dataType.simpleString() == "double"
    # Uma partição, um arquivo: sem a reorganização seriam dois por partição.
    files = {p.parent.name: p for p in (tmp_path / "lake/gold/t").rglob("*.parquet")}
    assert set(files) == {"month=2026-09", "month=2026-10"}
    assert len(list((tmp_path / "lake/gold/t").rglob("*.parquet"))) == 2

    # Incremental: só outubro é trocado, e setembro não é regravado.
    october = spark.createDataFrame([("2026-10", k, 2.0) for k in range(10)], schema)
    write_table(
        october, settings, "gold", "t", partition_by=["month"], replace_where="month = '2026-10'"
    )
    rows = read_table(spark, settings, "gold", "t").groupBy("month", "value").count().collect()
    assert {(r["month"], r["value"], r["count"]) for r in rows} == {
        ("2026-09", 1.0, 40),
        ("2026-10", 2.0, 10),
    }
    assert files["month=2026-09"].exists()
    # O Delta recusa linha fora da fatia declarada.
    with pytest.raises(Exception, match="replaceWhere|DELTA_REPLACE_WHERE"):
        write_table(
            first, settings, "gold", "t", partition_by=["month"], replace_where="month = '2026-10'"
        )
    # Sem replace_where a tabela inteira é sobrescrita, inclusive o esquema.
    write_table(october.drop("value"), settings, "gold", "t")
    assert read_table(spark, settings, "gold", "t").columns == ["month", "key"]

    # Compactação: vários arquivos pequenos viram um.
    for k in range(3):
        piece = spark.createDataFrame([("2026-11", k)], "month string, key int")
        piece.write.format("delta").mode("append").save(str(tmp_path / "lake/gold/t"))
    assert compact_table(spark, settings, "gold", "t") >= 3
    assert read_table(spark, settings, "gold", "t").count() == 13
