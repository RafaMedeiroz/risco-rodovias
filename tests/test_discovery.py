"""A página de teste copia as linhas da página real de 25/12/2026, com os defeitos dela."""

from __future__ import annotations

import pytest

from risco_rodovias import discovery
from risco_rodovias.discovery import DiscoveryError, current_sources, parse_links
from risco_rodovias.ingest import Sources

ID_2027 = "1NovoAnoNaPagina0000000000000027x"
ID_2026 = "1A3IirNm0AzRaSosA1IS94DOVmvKsn0Ol"
ID_2025 = "1-G3MdmHBt6CprDwcW99xxC4BZ2DU5ryR"
ID_2024 = "14lB0vqMFkaZj8HZ44b0njYgxs9nAN8KO"
ID_2016 = "16qooQl_ySoW61CrtsBbreBVNPYlEkoYm"
KNOWN = {2024: "antigo-2024", 2025: "antigo-2025"}


def link(file_id: str, text: str = "Baixar planilha") -> str:
    url = f"https://drive.google.com/file/d/{file_id}/view?usp=sharing/download"
    return f'<a href="{url}" target="_blank">{text}</a>'


def line(year: int, *links: str, kind: str = "Agrupados por ocorrência") -> str:
    return (
        f"<tr><td><p>Documento CSV de Acidentes&nbsp;{year} ({kind})</p></td>"
        f"<td><p>{''.join(links)}</p></td></tr>"
    )


ROW_2026 = line(2026, link(ID_2026), link(ID_2025, "&nbsp;"))
ROW_2025 = line(2025, link(ID_2025), link(ID_2024, ""))
ROW_2024 = line(2024, link(ID_2024))
OTHERS = (
    line(2026, link("1B_rvx1kPHuFowP5rs84ZO-57gN8yUs85"), kind="Agrupados por pessoa")
    + line(2016, link(ID_2016))
    + "<tr><td>Documento CSV de multas 2026</td><td>"
    + link("1tGlevmqNhFZflvP02-ZDika6mVcH5dmG")
    + "</td></tr><tr><td>Dicionário de Dados - Acidentes</td>"
    + '<td><a href="/prf/pt-br/dicionario-acidentes">ACESSE AQUI</a></td></tr>'
)


def page(*rows: str) -> str:
    header = "<tr><td><strong>Referência</strong></td><td><strong>Link</strong></td></tr>"
    return f"<html><body><h1>Dados</h1><table>{header}{''.join(rows)}</table></body></html>"


def test_reads_the_visible_link_of_each_year_and_ignores_leftovers():
    # 2026 é um ano que o código ainda não conhecia; 2016 fica antes do recorte.
    found = parse_links(page(ROW_2026, ROW_2025, ROW_2024, OTHERS), KNOWN)
    assert found == {2024: ID_2024, 2025: ID_2025, 2026: ID_2026}


def test_accepts_other_drive_addresses_and_split_link_text():
    other = f'<a href="https://drive.google.com/uc?export=download&amp;id={ID_2025}">Baixar</a>'
    split = link(ID_2024, "<span>Baixar planilh</span>") + "a"
    assert parse_links(page(line(2025, other), line(2024, split)), KNOWN) == {
        2024: ID_2024,
        2025: ID_2025,
    }


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "nenhum arquivo"),
        ([ROW_2025], r"faltam anos na página: \[2024\]"),
        ([line(2027, link(ID_2027)), ROW_2025, ROW_2024], r"faltam anos na página: \[2026\]"),
        ([line(2026, link(ID_2025)), ROW_2025, ROW_2024], "mesmo arquivo"),
        ([line(2025, link(ID_2025), link(ID_2026)), ROW_2024], "2025 tem 2 links"),
        ([line(2025, link(ID_2025, "")), ROW_2024], "2025 tem 0 links"),
        ([line(2025, '<a href="https://outro.example/d/x">Baixar</a>')], "2025 tem 0 links"),
        ([ROW_2025, line(2025, link(ID_2026)), ROW_2024], "duas linhas"),
    ],
)
def test_refuses_a_page_that_does_not_add_up(rows, message):
    with pytest.raises(DiscoveryError, match=message):
        parse_links(page(*rows), KNOWN)


def test_current_sources_uses_the_page_and_falls_back_with_a_warning(tmp_path, monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(discovery.time, "sleep", waits.append)
    official = tmp_path / "pagina.html"
    sources = Sources("teste", "https://exemplo/{file_id}", KNOWN, page_url=official.as_uri())

    # Página fora do ar: tenta de novo e fica com os links conhecidos.
    same, warning = current_sources(sources)
    assert same == sources and warning and "usando os já conhecidos" in warning
    assert waits == list(discovery.RETRY_WAITS)

    official.write_text("<html>Página em manutenção</html>", "utf-8")
    same, warning = current_sources(sources)
    assert same == sources and warning and "nenhum arquivo" in warning

    official.write_text(page(ROW_2026, ROW_2025, ROW_2024), "utf-8")
    today, warning = current_sources(sources)
    assert warning is None
    assert today.url_for(2026) == f"https://exemplo/{ID_2026}"


def test_sources_without_an_official_page_are_kept():
    sources = Sources("teste", "https://exemplo/{file_id}", KNOWN)
    assert current_sources(sources) == (sources, None)
