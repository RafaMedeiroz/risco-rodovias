"""Ingestão: baixa os arquivos anuais de acidentes da PRF para a área de landing.

Cada ano vira ``<landing>/year=AAAA/`` com o CSV extraído e um ``_manifest.json``
(hash, tamanho, data do download). O hash permite saber se a PRF republicou o
arquivo: o ano corrente é atualizado todo mês e anos fechados recebem correções.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import yaml

MANIFEST_NAME = "_manifest.json"
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024
_ZIP_MAGIC = b"PK\x03\x04"
USER_AGENT = "risco-rodovias (dados abertos PRF)"


class IngestError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sources:
    dataset: str
    download_url: str
    files: dict[int, str]
    page_url: str | None = None  # página oficial de onde saem os links

    def url_for(self, year: int) -> str:
        try:
            return self.download_url.format(file_id=self.files[year])
        except KeyError:
            raise IngestError(
                f"Ano {year} não está na página da PRF nem em prf_sources.yml "
                f"(disponíveis: {sorted(self.files)})."
            ) from None


@dataclass(frozen=True)
class Manifest:
    year: int
    file_id: str
    sha256: str
    zip_bytes: int
    csv_files: list[str]
    downloaded_at: str


@dataclass(frozen=True)
class IngestResult:
    year: int
    status: str  # "novo" | "atualizado" | "inalterado"
    manifest: Manifest


def load_sources() -> Sources:
    text = resources.files("risco_rodovias").joinpath("conf", "prf_sources.yml").read_text("utf-8")
    raw = yaml.safe_load(text)
    return Sources(
        dataset=raw["dataset"],
        download_url=raw["download_url"],
        files={int(year): str(file_id) for year, file_id in raw["files"].items()},
        page_url=raw["page_url"],
    )


def read_manifest(year_dir: Path) -> Manifest | None:
    path = year_dir / MANIFEST_NAME
    if not path.exists():
        return None
    return Manifest(**json.loads(path.read_text("utf-8")))


def ingest_year(
    year: int, landing_dir: Path, sources: Sources | None = None, keep_zip: Path | None = None
) -> IngestResult:
    """Baixa o arquivo de um ano e o instala na landing, se for novo ou tiver mudado.

    ``keep_zip`` guarda também o zip original nesse caminho, depois de aberto e conferido.
    """
    sources = sources or load_sources()
    year_dir = landing_dir / f"year={year}"
    previous = read_manifest(year_dir)

    with tempfile.TemporaryDirectory(prefix="risco-ingest-") as tmp:
        zip_path = Path(tmp) / f"datatran{year}.zip"
        sha256, size = _download(sources.url_for(year), zip_path)

        if previous is not None and previous.sha256 == sha256:
            if keep_zip is not None:
                shutil.copyfile(zip_path, keep_zip)
            return IngestResult(year, "inalterado", previous)

        staged = Path(tmp) / "extracted"
        csv_files = _extract_csvs(zip_path, staged)
        manifest = Manifest(
            year=year,
            file_id=sources.files[year],
            sha256=sha256,
            zip_bytes=size,
            csv_files=csv_files,
            downloaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        (staged / MANIFEST_NAME).write_text(
            json.dumps(asdict(manifest), indent=2, ensure_ascii=False), "utf-8"
        )

        # Troca o diretório do ano de uma vez, para a landing nunca ficar com
        # CSV de uma versão e manifesto de outra.
        if year_dir.exists():
            shutil.rmtree(year_dir)
        year_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged), str(year_dir))
        if keep_zip is not None:
            shutil.copyfile(zip_path, keep_zip)

    return IngestResult(year, "atualizado" if previous else "novo", manifest)


def _download(url: str, dest: Path) -> tuple[str, int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(request, timeout=120) as response, dest.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_DOWNLOAD_BYTES:
                raise IngestError(f"Download passou de {MAX_DOWNLOAD_BYTES} bytes: {url}")
            digest.update(chunk)
            out.write(chunk)

    with dest.open("rb") as f:
        if f.read(4) != _ZIP_MAGIC:
            # O Drive responde 200 com uma página HTML quando o link muda ou
            # quando pede confirmação; sem esta checagem o erro só apareceria
            # lá na frente, na leitura do CSV.
            raise IngestError(
                f"A resposta de {url} não é um arquivo zip. "
                "Confira o link do ano na página de dados abertos da PRF."
            )
    return digest.hexdigest(), size


def _extract_csvs(zip_path: Path, dest_dir: Path) -> list[str]:
    dest_dir.mkdir(parents=True)
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            # Usa só o nome do arquivo: um caminho dentro do zip não pode
            # escolher onde o conteúdo é gravado.
            name = Path(member.filename).name
            if member.is_dir() or not name.lower().endswith(".csv"):
                continue
            with archive.open(member) as src, (dest_dir / name).open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(name)
    if not extracted:
        raise IngestError(f"Nenhum CSV dentro de {zip_path.name}.")
    return sorted(extracted)
