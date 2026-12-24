"""Mapa dos corredores: um HTML único, com os dados embutidos.

A unidade do mapa é o **corredor** (a rodovia dentro de uma UF, ou a rodovia
inteira), desenhado como linha contínua. O trecho de 1 km aparece como detalhe:
no perfil ao longo do km e nos pontos que surgem ao aproximar.

Nada é calculado aqui. As tabelas vêm prontas de ``corridors.py``; este módulo
só as empacota de forma compacta e as entrega ao molde HTML. A escala de cor é
sempre a mesma: a taxa por km dividida pela taxa por km de toda a malha
federal ("× a média"). Sem dado de tráfego, é por quilômetro, não por veículo.
"""

from __future__ import annotations

import datetime as dt
import json
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from risco_rodovias.corridors import RATE_COLUMNS, SEVERITIES, VALUE_COLUMNS
from risco_rodovias.gold import N_WINDOWS

_MONTHS = (
    "janeiro", "fevereiro", "março", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
)  # fmt: skip
_PLACEHOLDER = "/*__DATA__*/null"
# Camadas do mapa, na ordem em que o molde as lê: 12 meses e 36 meses (com
# vítima, grave ou fatal, mortes) e a previsão do mês (com vítima, grave).
LAYERS = VALUE_COLUMNS
MATRIX_COLUMNS = ("victims_36m", "severe_36m", "deaths_36m", "expected_victims", "expected_severe")
_BRASILIA = (-15.79, -47.88)
_COORD_SCALE = 10_000  # 4 casas decimais: cerca de 11 m


def month_label(month: dt.date) -> str:
    return f"{_MONTHS[month.month - 1]} de {month.year}"


def _months_before(month: dt.date, n: int) -> dt.date:
    index = month.year * 12 + month.month - 1 - n
    return dt.date(index // 12, index % 12 + 1, 1)


def _number(value: Any, digits: int = 2) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _deltas(values: np.ndarray) -> list[int]:
    """Coordenadas como inteiros, a primeira absoluta e as demais em diferença."""
    scaled = np.round(values * _COORD_SCALE).astype(int)
    return [int(scaled[0]), *np.diff(scaled).tolist()]


def _summary(row: pd.Series) -> dict:
    """Indicadores de um corredor, de ``gold.corridors``, para o molde."""
    return {
        "id": row["corridor_id"],
        "br": int(row["br"]),
        "ext": int(row["extent_km"]),
        "known": int(row["known_km"]),
        "pattern": row["pattern"],
        "conc": _number(row["concentration"], 3),
        "half": _number(row["half_extent_share"], 3),
        "above": _number(row["extent_above_median_share"], 3),
        "empty": _number(row["extent_without_severe_share"], 3),
        "share": _number(row["severe_share"], 3),
        "leth": _number(row["deaths_per_100_accidents"], 1),
        "count": [_number(row[name], 1) for name in LAYERS],
        "rate": [_number(row[RATE_COLUMNS[name]]) for name in LAYERS],
        "rel": [_number(row[f"{name}_rel"]) or 0.0 for name in LAYERS],
        "trend": [
            [
                row[f"trend_{sev}"],
                _number(row[f"trend_{sev}_change"], 3),
                int(row[f"{sev}_12m"]),
                int(row[f"{sev}_prev12m"]),
            ]
            for sev in SEVERITIES
        ],
    }


def _matrix(cells: pd.DataFrame | None) -> list[list[float]]:
    """``(dow, window)`` -> lista de 28 valores por coluna; a previsão vira média por dia."""
    grid = np.zeros((len(MATRIX_COLUMNS), 7 * N_WINDOWS))
    if cells is not None:
        slot = ((cells["dow"] - 1) * N_WINDOWS + cells["window"]).to_numpy(dtype=int)
        days = np.maximum(cells["n_days"].to_numpy(dtype=float), 1.0)
        for i, name in enumerate(MATRIX_COLUMNS):
            values = cells[name].to_numpy(dtype=float)
            grid[i, slot] = values / days if name.startswith("expected") else values
    return [[round(float(v), 4) for v in line] for line in grid]


def _track(track: pd.DataFrame, national_per_km: list[float]) -> dict:
    """Quilômetros de um corredor ``(uf, br)``, em colunas compactas."""
    track = track.sort_values("km_segment").reset_index(drop=True)
    km = track["km_segment"].to_numpy()
    starts = np.flatnonzero(np.concatenate([[True], np.diff(km) != 1]))
    ends = np.concatenate([starts[1:], [len(km)]])

    parts = []
    part = track["part"].to_numpy()
    for value in pd.unique(part[part >= 0]):
        rows = np.flatnonzero(part == value)
        lon = track["longitude"].to_numpy()[rows]
        lat = track["latitude"].to_numpy()[rows]
        parts.append([int(rows[0]), _deltas(lon), _deltas(lat)])

    place = track["municipio"].fillna("").str.title()
    changed = np.flatnonzero((place != place.shift()).to_numpy())
    raw, smooth = [], []
    for name, per_km in zip(LAYERS, national_per_km, strict=True):
        values = track[name].to_numpy(dtype=float)
        integer = not name.startswith("expected")
        raw.append([int(v) if integer else round(float(v), 3) for v in values])
        # Média móvel já na escala do mapa: décimos de "× a média nacional".
        relative = track[f"{name}_smooth"].to_numpy(dtype=float) / per_km if per_km else values * 0
        smooth.append(np.round(relative * 10).astype(int).tolist())
    return {
        "runs": [[int(km[a]), int(b - a)] for a, b in zip(starts, ends, strict=True)],
        "parts": parts,
        "places": [[int(i), place.iloc[i]] for i in changed],
        "raw": raw,
        "smooth": smooth,
    }


def _order_members(br: int, members: list[dict]) -> list[dict]:
    """Ordem das UFs ao longo da rodovia, pelo sentido em que o km cresce.

    Radiais (BR-0xx) saem de Brasília; transversais (BR-2xx) vão de leste para
    oeste; as demais, de norte para sul. É aproximado e só serve para
    enfileirar os perfis das UFs.
    """

    def key(member: dict) -> float:
        lat, lon = member["_center"]
        if br < 100:
            return float(np.hypot(lat - _BRASILIA[0], lon - _BRASILIA[1]))
        return -lon if 200 <= br < 300 else -lat

    return sorted(members, key=key)


def build_payload(
    corridor_km: pd.DataFrame,
    corridors: pd.DataFrame,
    matrix: pd.DataFrame,
    ref_month: dt.date,
) -> dict:
    """Junta as três tabelas de corredor no objeto que o molde HTML lê."""
    by_uf = corridors[corridors["level"] == "uf"].sort_values(["br", "uf"])
    by_br = corridors[corridors["level"] == "br"].sort_values("br")
    extent = float(by_uf["extent_km"].sum())
    national_per_km = [float(by_uf[name].sum()) / extent for name in LAYERS]
    victims = float(by_uf["victims_36m"].sum())

    cells = {key: group for key, group in matrix.groupby("corridor_id")}
    tracks = {key: group for key, group in corridor_km.groupby(["uf", "br"])}

    entries = []
    for _, row in by_uf.iterrows():
        track = tracks[(row["uf"], row["br"])]
        drawn = track[track["part"] >= 0]
        entry = {
            **_summary(row),
            "uf": row["uf"],
            "km0": int(row["km_min"]),
            "km1": int(row["km_max"]),
            **_track(track, national_per_km),
            "matrix": _matrix(cells.get(row["corridor_id"])),
            "_center": (
                (float(drawn["latitude"].mean()), float(drawn["longitude"].mean()))
                if len(drawn)
                else (0.0, 0.0)
            ),
        }
        entries.append(entry)

    roads = []
    for _, row in by_br.iterrows():
        members = _order_members(int(row["br"]), [e for e in entries if e["br"] == int(row["br"])])
        roads.append(
            {
                **_summary(row),
                "members": [entries.index(m) for m in members],
                "matrix": _matrix(cells.get(row["corridor_id"])),
            }
        )
    for entry in entries:
        del entry["_center"]

    return {
        "month_label": month_label(ref_month),
        "history_from": {
            "12m": month_label(_months_before(ref_month, 12)),
            "36m": month_label(_months_before(ref_month, 36)),
        },
        "history_to": month_label(_months_before(ref_month, 1)),
        "coord_scale": _COORD_SCALE,
        "national": {
            "extent_km": int(extent),
            "per_km": [round(v, 5) for v in national_per_km],
            "severe_share": round(float(by_uf["severe_36m"].sum()) / victims, 3),
            "lethality": round(100 * float(by_uf["deaths_36m"].sum()) / victims, 1),
        },
        "corridors": entries,
        "roads": roads,
    }


def write_map(payload: dict, out_path: Path) -> int:
    """Grava o HTML e devolve quantos corredores ``(uf, br)`` entraram."""
    template = (
        resources.files("risco_rodovias").joinpath("conf", "map_template.html").read_text("utf-8")
    )
    if _PLACEHOLDER not in template:
        raise RuntimeError("O molde do mapa perdeu o marcador de dados.")
    # "</" não pode aparecer cru dentro de <script>: um nome de município com
    # essa sequência fecharia a tag.
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(template.replace(_PLACEHOLDER, data), "utf-8")
    return len(payload["corridors"])
