from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from risco_rodovias.ingest import IngestError, Sources, ingest_year, load_sources, read_manifest


def _sources(remote: Path) -> Sources:
    """Fonte falsa servida do disco: ``file://`` exercita o mesmo caminho do download."""
    return Sources(
        dataset="teste",
        download_url=f"{remote.as_uri()}/{{file_id}}",
        files={2024: "datatran2024.zip"},
    )


def _make_zip(path: Path, members: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


def test_packaged_sources_cover_2017_onwards():
    sources = load_sources()
    assert min(sources.files) == 2017
    assert sources.files[2024] in sources.url_for(2024)
    with pytest.raises(IngestError):
        sources.url_for(1999)


def test_ingest_is_idempotent_and_detects_republished_files(tmp_path):
    remote, landing = tmp_path / "remote", tmp_path / "landing"
    _make_zip(remote / "datatran2024.zip", {"datatran2024.csv": "id;uf\n1;SP\n"})
    sources = _sources(remote)

    first = ingest_year(2024, landing, sources)
    assert first.status == "novo"
    assert (landing / "year=2024" / "datatran2024.csv").read_text() == "id;uf\n1;SP\n"
    assert read_manifest(landing / "year=2024") == first.manifest

    assert ingest_year(2024, landing, sources).status == "inalterado"

    # A PRF republica o ano com correções: o conteúdo antigo sai inteiro.
    _make_zip(remote / "datatran2024.zip", {"datatran2024_v2.csv": "id;uf\n1;RJ\n"})
    third = ingest_year(2024, landing, sources)
    assert third.status == "atualizado"
    assert third.manifest.sha256 != first.manifest.sha256
    assert sorted(p.name for p in (landing / "year=2024").iterdir()) == [
        "_manifest.json",
        "datatran2024_v2.csv",
    ]


def test_html_response_instead_of_zip_is_an_error_and_keeps_landing_intact(tmp_path):
    remote, landing = tmp_path / "remote", tmp_path / "landing"
    _make_zip(remote / "datatran2024.zip", {"datatran2024.csv": "id\n1\n"})
    sources = _sources(remote)
    ingest_year(2024, landing, sources)

    (remote / "datatran2024.zip").write_text("<html>Arquivo não encontrado</html>")
    with pytest.raises(IngestError, match="não é um arquivo zip"):
        ingest_year(2024, landing, sources)
    assert (landing / "year=2024" / "datatran2024.csv").exists()


def test_zip_member_paths_cannot_escape_the_landing(tmp_path):
    remote, landing = tmp_path / "remote", tmp_path / "landing"
    _make_zip(
        remote / "datatran2024.zip",
        {"../../fora.csv": "id\n1\n", "leia-me.txt": "ignorado", "sub/dentro.csv": "id\n2\n"},
    )
    result = ingest_year(2024, landing, _sources(remote))

    assert result.manifest.csv_files == ["dentro.csv", "fora.csv"]
    assert not (tmp_path / "fora.csv").exists()
    assert sorted(p.name for p in (landing / "year=2024").iterdir()) == [
        "_manifest.json",
        "dentro.csv",
        "fora.csv",
    ]
