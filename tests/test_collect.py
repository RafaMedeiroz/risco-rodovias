from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from risco_rodovias import cli, discovery
from risco_rodovias.collect import collect, read_state
from risco_rodovias.ingest import Sources


@pytest.fixture
def prf(tmp_path, monkeypatch):
    """Uma PRF de mentira no disco, com 2024 e 2025 publicados."""
    monkeypatch.setattr(discovery.time, "sleep", lambda _: None)
    remote = tmp_path / "remote"
    remote.mkdir()
    publish(remote, 2024, "id\n1\n")
    publish(remote, 2025, "id\n2\n")
    return remote


def publish(remote: Path, year: int, content: str) -> None:
    with zipfile.ZipFile(remote / str(year), "w") as archive:
        info = zipfile.ZipInfo(f"datatran{year}.csv")  # data fixa: mesmo conteúdo, mesmo hash
        archive.writestr(info, content)


def sources(remote: Path, *years: int, page_url: str | None = None) -> Sources:
    return Sources("teste", f"{remote.as_uri()}/{{file_id}}", {y: str(y) for y in years}, page_url)


def weekly_run(tmp_path: Path, feed: Sources):
    """Como no executor: a landing começa vazia e só o manifesto sobrevive."""
    out, state = tmp_path / "coleta", tmp_path / "manifesto.json"
    shutil.rmtree(tmp_path / "landing", ignore_errors=True)
    result = collect(tmp_path / "landing", state, out, feed)
    shutil.copy(out / "manifesto.json", state)
    zips = sorted(p.name for p in (out / "arquivos").iterdir())
    assert zips == sorted(result.changed.values())
    return result, (out / "manifesto.json").read_text("utf-8"), (out / "avisos.txt").read_text()


def test_only_changed_files_are_kept(tmp_path, prf):
    feed = sources(prf, 2024, 2025)
    first, manifest, warnings = weekly_run(tmp_path, feed)
    assert list(first.changed) == [2024, 2025] and warnings == ""
    sha = json.loads(manifest)["2025"]["sha256"]
    assert first.changed[2025] == f"datatran2025_{sha[:12]}.zip"

    second, same_manifest, _ = weekly_run(tmp_path, feed)
    assert second.changed == {} and second.unchanged == [2024, 2025]
    assert same_manifest == manifest

    publish(prf, 2025, "id\n2\n3\n")
    third, new_manifest, _ = weekly_run(tmp_path, feed)
    assert list(third.changed) == [2025] and third.unchanged == [2024]
    assert third.changed[2025] != first.changed[2025]
    assert json.loads(new_manifest)["2024"] == json.loads(manifest)["2024"]
    # A landing fica completa, para as regras de qualidade verem todos os anos.
    assert (tmp_path / "landing/year=2024/datatran2024.csv").exists()


def test_a_year_that_fails_keeps_its_previous_version_and_becomes_a_warning(tmp_path, prf):
    feed = sources(prf, 2024, 2025)
    _, before, _ = weekly_run(tmp_path, feed)
    (prf / "2024").write_text("<html>Limite de downloads atingido</html>")
    publish(prf, 2025, "id\n9\n")

    result, after, warnings = weekly_run(tmp_path, feed)

    assert list(result.changed) == [2025]
    assert json.loads(after)["2024"] == json.loads(before)["2024"]
    assert "2024 não foi baixado" in warnings and warnings.count("\n") == 1


def test_page_down_uses_the_links_of_the_last_collection(tmp_path, prf):
    weekly_run(tmp_path, sources(prf, 2024, 2025))
    # O código só conhece 2024; 2025 veio da página em uma coleta anterior.
    offline = sources(prf, 2024, page_url=(tmp_path / "fora-do-ar.html").as_uri())

    result, _, warnings = weekly_run(tmp_path, offline)

    assert result.unchanged == [2024, 2025]
    assert "usando os já conhecidos" in warnings


def test_a_new_link_to_the_same_file_only_updates_the_manifest(tmp_path, prf):
    weekly_run(tmp_path, sources(prf, 2024))
    shutil.copy(prf / "2024", prf / "outro-link")
    moved = Sources("teste", f"{prf.as_uri()}/{{file_id}}", {2024: "outro-link"})
    state = tmp_path / "manifesto.json"
    before = read_state(state)[2024]

    # A coleta anterior não pode prevalecer sobre um link que a página mostrou.
    page = tmp_path / "pagina.html"
    page.write_text("")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(discovery, "parse_links", lambda html, known: moved.files)
        moved = Sources(moved.dataset, moved.download_url, moved.files, page.as_uri())
        result, _, _ = weekly_run(tmp_path, moved)

    after = read_state(state)[2024]
    assert result.changed == {}
    assert after.file_id == "outro-link"
    assert (after.sha256, after.downloaded_at) == (before.sha256, before.downloaded_at)


def test_collect_command_reports_changes_and_warnings(tmp_path, prf, monkeypatch, capsys):
    monkeypatch.setattr("risco_rodovias.collect.load_sources", lambda: sources(prf, 2024, 2030))
    monkeypatch.setenv("RISCO_DATA_ROOT", str(tmp_path / "data"))
    argv = ["collect", "--state", str(tmp_path / "nada.json"), "--out", str(tmp_path / "coleta")]

    cli.main(argv)

    out = capsys.readouterr().out
    assert "collect 2024: arquivo novo (datatran2024_" in out
    assert "aviso: 2030 não foi baixado" in out
