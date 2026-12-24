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
