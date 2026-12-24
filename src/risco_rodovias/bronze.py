"""Bronze: os CSVs da PRF como vieram, só alinhados a um contrato de colunas.

Nada é convertido nem descartado aqui: todas as colunas ficam como texto. O que
esta camada resolve é a variação entre arquivos (codificação, separador, nome e
ordem das colunas), para que o silver trabalhe sobre uma estrutura estável.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# Contrato: as 30 variáveis do dicionário oficial "acidentes agrupados por
# ocorrência (2017 em diante)", na ordem do dicionário.
CONTRACT_COLUMNS: tuple[str, ...] = (
    "id",
    "data_inversa",
    "dia_semana",
    "horario",
    "uf",
    "br",
    "km",
    "municipio",
    "causa_acidente",
    "tipo_acidente",
    "classificacao_acidente",
    "fase_dia",
    "sentido_via",
    "condicao_meteorologica",
    "tipo_pista",
    "tracado_via",
    "uso_solo",
    "pessoas",
    "mortos",
    "feridos_leves",
    "feridos_graves",
    "ilesos",
    "ignorados",
    "feridos",
    "veiculos",
    "latitude",
    "longitude",
    "regional",
    "delegacia",
    "uop",
)

# Grafias que aparecem nos arquivos para a mesma variável do dicionário.
COLUMN_ALIASES: dict[str, str] = {
    "condicao_metereologica": "condicao_meteorologica",
}

_YEAR_DIR = re.compile(r"year=(\d{4})$")


def normalize_column_name(name: str) -> str:
    """``"Condição_Metereologica "`` -> ``"condicao_meteorologica"``."""
    name = name.replace("\ufeff", "").replace("ï»¿", "")
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    snake = re.sub(r"[^0-9a-zA-Z]+", "_", ascii_name).strip("_").lower()
    return COLUMN_ALIASES.get(snake, snake)


def sniff_csv_format(path: Path, sample_bytes: int = 256 * 1024) -> tuple[str, str]:
    """Descobre codificação e separador olhando o começo do arquivo.

    A PRF já publicou arquivos em Latin-1 e em UTF-8, com ``;`` e com ``,``.
    Um arquivo que decodifica como UTF-8 válido e tem bytes não ASCII é UTF-8;
    texto em Latin-1 com acentos praticamente nunca passa nesse teste.
    """
    with path.open("rb") as f:
        sample = f.read(sample_bytes)
    # Corta no último fim de linha para não partir um caractere multibyte.
    cut = sample.rfind(b"\n")
    body = sample[: cut + 1] if cut != -1 else sample
    try:
        body.decode("utf-8")
        encoding = "UTF-8"
    except UnicodeDecodeError:
        encoding = "ISO-8859-1"

    header = body.split(b"\n", 1)[0]
    separator = ";" if header.count(b";") >= header.count(b",") else ","
    return encoding, separator


def read_year(spark: SparkSession, year_dir: Path, ingested_at: str) -> DataFrame:
    """Lê os CSVs de um ano e devolve as colunas do contrato, todas como texto."""
    match = _YEAR_DIR.search(year_dir.name)
    if not match:
        raise ValueError(f"Diretório fora do padrão year=AAAA: {year_dir}")
    year = int(match.group(1))

    frames = []
    for csv_path in sorted(year_dir.glob("*.csv")):
        encoding, separator = sniff_csv_format(csv_path)
        raw = (
            spark.read.option("header", "true")
            .option("sep", separator)
            .option("encoding", encoding)
            .option("quote", '"')
            .option("escape", '"')
            .option("inferSchema", "false")
            .csv(str(csv_path))
            .withColumn("_source_file", F.col("_metadata.file_path"))
        )
        frames.append(_conform(raw))
    if not frames:
        raise FileNotFoundError(f"Nenhum CSV em {year_dir}")

    df = frames[0]
    for other in frames[1:]:
        df = df.unionByName(other)
    return df.withColumn("_source_year", F.lit(year)).withColumn(
        "_ingested_at", F.lit(ingested_at).cast("timestamp")
    )


def _conform(raw: DataFrame) -> DataFrame:
    """Renomeia para o contrato, cria como nulo o que falta e guarda o que sobra."""
    renamed = raw
    seen: set[str] = set()
    for original in raw.columns:
        if original == "_source_file":
            continue
        normalized = normalize_column_name(original)
        if normalized in seen:
            raise ValueError(f"Duas colunas do arquivo viram {normalized!r} após normalização.")
        seen.add(normalized)
        if normalized != original:
            renamed = renamed.withColumnRenamed(original, normalized)

    extras = sorted(seen - set(CONTRACT_COLUMNS))
    contract = [
        F.col(c).cast("string").alias(c) if c in seen else F.lit(None).cast("string").alias(c)
        for c in CONTRACT_COLUMNS
    ]
    # Coluna que a fonte passou a publicar e o contrato ainda não conhece: não
    # quebra a carga e não se perde, fica aqui até alguém decidir o que fazer.
    rescued = (
        F.to_json(F.struct(*[F.col(c) for c in extras])) if extras else F.lit(None).cast("string")
    )
    return renamed.select(*contract, rescued.alias("_rescued_data"), "_source_file")


def build_bronze(
    spark: SparkSession, landing_dir: Path, ingested_at: str, years: list[int] | None = None
) -> DataFrame:
    """Une os anos da landing: todos, ou só os de ``years`` (carga incremental).

    Cada ano é lido separadamente porque o cabeçalho muda entre arquivos: ler
    tudo de uma vez faria o Spark aplicar o cabeçalho do primeiro aos demais.
    """
    year_dirs = sorted(p for p in landing_dir.glob("year=*") if p.is_dir())
    if not year_dirs:
        raise FileNotFoundError(f"Landing vazia: {landing_dir}. Rode a ingestão antes.")
    if years is not None:
        wanted = {f"year={year}" for year in years}
        year_dirs = [p for p in year_dirs if p.name in wanted]
        if len(year_dirs) != len(wanted):
            raise FileNotFoundError(f"Ano pedido não está na landing: {sorted(wanted)}")

    df = read_year(spark, year_dirs[0], ingested_at)
    for year_dir in year_dirs[1:]:
        df = df.unionByName(read_year(spark, year_dir, ingested_at))
    return df
