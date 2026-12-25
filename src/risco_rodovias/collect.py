"""Coleta agendada: baixa todos os anos e separa só o que mudou desde a última.

A PRF substitui o arquivo no lugar, sem guardar a versão anterior. Aqui cada
versão vira um arquivo com o hash no nome, e um manifesto diz qual é a atual de
cada ano. Quem guarda os dois é o workflow ``coletar.yml``; este módulo só lê o
manifesto anterior e escreve em ``out``:

``manifesto.json``  a versão atual de cada ano (igual, byte a byte, se nada mudou)
``arquivos/``       os zips novos, como vieram da PRF
``avisos.txt``      o que saiu do esperado; vazio quando está tudo certo

Um ano que falha não impede os outros: ele mantém a versão anterior no
manifesto e entra nos avisos.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from risco_rodovias.discovery import current_sources, with_retries
from risco_rodovias.ingest import IngestError, Manifest, Sources, ingest_year, load_sources


@dataclass(frozen=True)
class Collection:
    changed: dict[int, str]  # ano -> nome do zip novo
    unchanged: list[int]
    warnings: list[str]


def collect(
    landing_dir: Path, state_path: Path, out_dir: Path, sources: Sources | None = None
) -> Collection:
    previous = read_state(state_path)
    sources = sources or load_sources()
    # O link da última coleta é mais recente que o do código: serve melhor de reserva.
    known = sources.files | {year: manifest.file_id for year, manifest in previous.items()}
    sources, warning = current_sources(replace(sources, files=known))
    warnings = [warning] if warning else []

    files_dir = out_dir / "arquivos"
    shutil.rmtree(files_dir, ignore_errors=True)
    files_dir.mkdir(parents=True)
    state, changed, unchanged = dict(previous), {}, []
    for year in sorted(sources.files):
        zip_path = files_dir / f"datatran{year}.zip"
        try:
            manifest = _ingest(year, landing_dir, sources, zip_path)
        except (IngestError, OSError, zipfile.BadZipFile) as reason:
            warnings.append(f"{year} não foi baixado: {reason}")
            continue
        last = previous.get(year)
        if last is not None and last.sha256 == manifest.sha256:
            zip_path.unlink()
            # Mesmo conteúdo: fica a data da primeira vez, e só o link pode mudar.
            state[year] = replace(last, file_id=sources.files[year])
            unchanged.append(year)
        else:
            versioned = zip_path.with_name(f"datatran{year}_{manifest.sha256[:12]}.zip")
            changed[year] = zip_path.rename(versioned).name
            state[year] = manifest

    write_state(out_dir / "manifesto.json", state)
    (out_dir / "avisos.txt").write_text("".join(f"- {w}\n" for w in warnings), "utf-8")
    return Collection(changed, unchanged, warnings)


def _ingest(year: int, landing_dir: Path, sources: Sources, zip_path: Path) -> Manifest:
    return with_retries(lambda: ingest_year(year, landing_dir, sources, zip_path)).manifest


def read_state(path: Path) -> dict[int, Manifest]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text("utf-8"))
    return {int(year): Manifest(**manifest) for year, manifest in raw.items()}


def write_state(path: Path, state: dict[int, Manifest]) -> None:
    raw = {str(year): asdict(state[year]) for year in sorted(state)}
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", "utf-8")
