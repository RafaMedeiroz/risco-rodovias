"""Descoberta dos links: lê na página oficial da PRF o arquivo de cada ano.

A página é uma tabela com uma linha por arquivo: o nome em uma célula e o link
do Google Drive na outra. O que esta leitura precisa evitar:

- **Links esquecidos.** Várias linhas têm um segundo link, sem texto, que ninguém
  vê na página e que aponta para o arquivo de outro ano. Só conta o link com texto.
- **Arquivos parecidos.** "Agrupados por pessoa" e as multas ficam na mesma página.
- **Página pela metade.** Link trocado ou linha faltando não pode virar dado errado
  em silêncio: ou a tabela inteira faz sentido, ou nada dela é usado e valem os
  links já conhecidos, com um aviso.
"""

from __future__ import annotations

import re
import time
import unicodedata
import urllib.request
from collections.abc import Callable
from dataclasses import replace
from html.parser import HTMLParser
from typing import TypeVar
from urllib.parse import parse_qs, urlparse

from risco_rodovias.ingest import USER_AGENT, Sources

MAX_PAGE_BYTES = 5 * 1024 * 1024
RETRY_WAITS = (5.0, 30.0)  # segundos entre as tentativas
_LABEL = re.compile(r"\bacidentes (\d{4}) ?\( ?agrupados por ocorrencia ?\)")
_DRIVE_HOSTS = {"drive.google.com", "docs.google.com", "drive.usercontent.google.com"}
_DRIVE_ID = re.compile(r"[\w-]{20,}", re.ASCII)

T = TypeVar("T")


class DiscoveryError(RuntimeError):
    """A página não abriu ou não está no formato esperado."""


def current_sources(sources: Sources) -> tuple[Sources, str | None]:
    """Fontes com os links de hoje, ou as mesmas fontes e um aviso se a página falhar."""
    if sources.page_url is None:
        return sources, None
    try:
        found = parse_links(fetch_page(sources.page_url), sources.files)
    except (DiscoveryError, OSError) as reason:
        return sources, f"links não lidos da página da PRF, usando os já conhecidos: {reason}"
    return replace(sources, files=found), None


def fetch_page(url: str) -> str:
    def read() -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read(MAX_PAGE_BYTES + 1)

    body = with_retries(read)
    if len(body) > MAX_PAGE_BYTES:
        raise DiscoveryError(f"a página passou de {MAX_PAGE_BYTES} bytes")
    return body.decode("utf-8", errors="replace")


def with_retries(action: Callable[[], T]) -> T:
    """Repete em falha de rede, que é comum no gov.br e no Drive. O resto sobe na hora."""
    for wait in RETRY_WAITS:
        try:
            return action()
        except OSError:
            time.sleep(wait)
    return action()


def parse_links(html: str, known: dict[int, str]) -> dict[int, str]:
    """Ano -> id no Drive do arquivo "Agrupados por ocorrência".

    ``known`` são os anos que a página precisa ter. Um ano novo só entra se
    continuar a sequência; anos anteriores ao primeiro conhecido são ignorados.
    """
    parser = _RowParser()
    parser.feed(html)
    parser.close()

    found: dict[int, str] = {}
    for row_text, links in parser.rows:
        label = _LABEL.search(_normalize(row_text))
        if label is None or int(label[1]) < min(known):
            continue
        year = int(label[1])
        ids = {_drive_id(href) for href, text in links if _normalize(text)} - {None}
        if len(ids) != 1:
            raise DiscoveryError(f"a linha de {year} tem {len(ids)} links visíveis do Drive")
        file_id = str(ids.pop())
        if found.setdefault(year, file_id) != file_id:
            raise DiscoveryError(f"{year} aparece em duas linhas com links diferentes")

    if not found:
        raise DiscoveryError('nenhum arquivo "Agrupados por ocorrência" na página')
    missing = set(range(min(known), max(*known, *found) + 1)) - set(found)
    if missing:
        raise DiscoveryError(f"faltam anos na página: {sorted(missing)}")
    if len(set(found.values())) != len(found):
        raise DiscoveryError("dois anos apontam para o mesmo arquivo")
    return dict(sorted(found.items()))


def _normalize(text: str) -> str:
    """Minúsculas, sem acento e com espaços simples (a página usa ``&nbsp;``)."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(plain.casefold().split())


def _drive_id(href: str) -> str | None:
    url = urlparse(href)
    if url.hostname not in _DRIVE_HOSTS:
        return None
    in_path = re.search(r"/d/([^/]+)", url.path)
    candidate = in_path[1] if in_path else parse_qs(url.query).get("id", [""])[0]
    return candidate if _DRIVE_ID.fullmatch(candidate) else None


class _RowParser(HTMLParser):
    """Separa cada ``<tr>`` em texto e links ``(href, texto do link)``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[str, list[tuple[str, str]]]] = []
        self._text: list[str] | None = None
        self._links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._end_row()
            self._text, self._links = [], []
        elif tag == "a" and self._text is not None:
            self._end_link()
            self._href, self._link_text = dict(attrs).get("href") or "", []
        elif self._text is not None:
            self._text.append(" ")  # texto de células vizinhas não gruda

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._end_link()
        elif tag in ("tr", "table"):
            self._end_row()

    def handle_data(self, data: str) -> None:
        if self._text is not None:
            self._text.append(data)
        if self._href is not None:
            self._link_text.append(data)

    def close(self) -> None:
        super().close()
        self._end_row()

    def _end_link(self) -> None:
        if self._href is not None:
            self._links.append((self._href, "".join(self._link_text)))
        self._href = None

    def _end_row(self) -> None:
        self._end_link()
        if self._text is not None:
            self.rows.append(("".join(self._text), self._links))
        self._text = None
