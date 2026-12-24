"""Configuração: onde ficam os arquivos brutos, as tabelas e os modelos.

Tudo fica debaixo de uma única pasta, ``./data`` por padrão. A variável de
ambiente ``RISCO_DATA_ROOT`` aponta para outro lugar (um disco maior, uma
pasta temporária nos testes).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

LAYERS = ("bronze", "silver", "gold")


@dataclass(frozen=True)
class Settings:
    data_root: Path

    @classmethod
    def from_env(cls) -> Settings:
        return cls(data_root=Path(os.getenv("RISCO_DATA_ROOT", "data")).expanduser().resolve())

    @property
    def landing_dir(self) -> Path:
        """Arquivos como vieram da fonte, um diretório por ano."""
        return self.data_root / "landing" / "prf" / "datatran"

    def table_path(self, layer: str, name: str) -> Path:
        if layer not in LAYERS:
            raise ValueError(f"Camada desconhecida: {layer!r}. Use uma de {LAYERS}.")
        return self.data_root / "lake" / layer / name
