"""Silver: acidentes tipados, validados, sem duplicatas e com chave de trecho.

Entrada: bronze (texto). Saída: duas tabelas.

``accidents``             um acidente por linha, pronto para análise e modelagem.
``accidents_quarantine``  linhas que falharam em uma regra obrigatória, com o
                          motivo. Nada é descartado em silêncio.

O trecho é a unidade do projeto: 1 km de uma rodovia dentro de um estado,
``UF-BR-KM`` (ex.: ``SP-116-0230``). A UF faz parte da chave porque a
quilometragem das rodovias federais reinicia a cada divisa estadual.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

# Caixa que contém o território brasileiro, com folga, incluindo Fernando de
# Noronha (BR-363). Serve para pegar coordenada trocada, zerada ou sem sinal.
LAT_MIN, LAT_MAX = -34.0, 5.5
LON_MIN, LON_MAX = -74.5, -32.0

UFS = (
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA",
    "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO",
)  # fmt: skip

_NULL_TOKENS = ("", "NA", "N/A", "NULL", "(NULL)", "NAN")

_CATEGORICAL = (
    "municipio",
    "causa_acidente",
    "tipo_acidente",
    "classificacao_acidente",
    "fase_dia",
    "sentido_via",
    "condicao_meteorologica",
    "tipo_pista",
    "tracado_via",
    "regional",
    "delegacia",
    "uop",
)
_COUNTS = (
    "pessoas",
    "mortos",
    "feridos_leves",
    "feridos_graves",
    "ilesos",
    "ignorados",
    "feridos",
    "veiculos",
)


def _text(name: str) -> Column:
    """Texto sem espaços sobrando; marcadores de vazio viram nulo."""
    cleaned = F.regexp_replace(F.trim(F.col(name)), r"\s+", " ")
    return F.when(F.upper(cleaned).isin(*_NULL_TOKENS), None).otherwise(cleaned)


def _number(name: str) -> Column:
    """Número com vírgula ou ponto decimal; texto inválido vira nulo, sem erro."""
    return F.expr(f"try_cast(replace(trim(`{name}`), ',', '.') as double)")


def _date(name: str) -> Column:
    """Os arquivos trazem ``aaaa-mm-dd`` e o dicionário promete ``dd/mm/aaaa``."""
    value = F.trim(F.col(name))
    iso = F.expr(f"try_to_timestamp(trim(`{name}`), 'yyyy-MM-dd')")
    br = F.expr(f"try_to_timestamp(trim(`{name}`), 'dd/MM/yyyy')")
    return (
        F.when(value.rlike(r"^\d{4}-\d{2}-\d{2}$"), iso)
        .when(value.rlike(r"^\d{2}/\d{2}/\d{4}$"), br)
        .cast("date")
    )


def parse_accidents(bronze: DataFrame) -> DataFrame:
    """Converte tipos e anota, em ``_reject_reasons``, as regras obrigatórias violadas."""
    # O cast fica dentro do when para só rodar em texto que casa com hh:mm: no
    # modo ANSI (padrão no Databricks) converter "" para inteiro é erro.
    time_text = F.trim(F.col("horario"))
    time_pattern = r"^(\d{1,2}):(\d{2})"
    is_time = time_text.rlike(time_pattern)
    hour = F.when(is_time, F.regexp_extract(time_text, time_pattern, 1).cast("int"))
    minute = F.when(is_time, F.regexp_extract(time_text, time_pattern, 2).cast("int"))
    lat, lon = _number("latitude"), _number("longitude")
    coords_ok = lat.between(LAT_MIN, LAT_MAX) & lon.between(LON_MIN, LON_MAX)

    typed = bronze.select(
        _number("id").cast("long").alias("accident_id"),
        _date("data_inversa").alias("occurred_date"),
        F.when(hour.between(0, 23), hour).alias("occurred_hour"),
        F.when(hour.between(0, 23) & minute.between(0, 59), minute).alias("occurred_minute"),
        F.upper(_text("uf")).alias("uf"),
        _number("br").cast("int").alias("br"),
        _number("km").alias("km"),
        *[_text(c).alias(c) for c in _CATEGORICAL],
        # O dicionário define uso_solo como "Urbano=Sim; Rural=Não".
        F.when(F.upper(_text("uso_solo")) == "SIM", True)
        .when(F.upper(_text("uso_solo")).isin("NÃO", "NAO"), False)
        .alias("is_urban"),
        *[_number(c).cast("int").alias(c) for c in _COUNTS],
        F.when(coords_ok, lat).alias("latitude"),
        F.when(coords_ok, lon).alias("longitude"),
        # Verdadeiro só quando a fonte trouxe coordenada e ela foi recusada.
        (lat.isNotNull() & lon.isNotNull() & ~coords_ok).alias("coords_rejected"),
        "_source_file",
        "_source_year",
        "_ingested_at",
    )

    rules = {
        "id_ausente": F.col("accident_id").isNull(),
        "data_invalida": F.col("occurred_date").isNull(),
        "hora_invalida": F.col("occurred_hour").isNull(),
        "uf_invalida": F.col("uf").isNull() | ~F.col("uf").isin(*UFS),
        "br_invalida": F.col("br").isNull() | (F.col("br") <= 0),
        "km_invalido": F.col("km").isNull() | (F.col("km") < 0),
    }
    reasons = F.array_compact(
        F.array(*[F.when(failed, F.lit(name)) for name, failed in rules.items()])
    )
    return typed.withColumn("_reject_reasons", reasons)


def enrich(valid: DataFrame) -> DataFrame:
    """Colunas derivadas que dependem de o registro já ter passado nas regras."""
    km_floor = F.floor("km").cast("int")
    return (
        valid.withColumn("km_segment", km_floor)
        .withColumn(
            "segment_id",
            F.concat_ws(
                "-",
                "uf",
                F.lpad(F.col("br").cast("string"), 3, "0"),
                F.lpad(km_floor.cast("string"), 4, "0"),
            ),
        )
        # Sem fuso (TIMESTAMP_NTZ): é a hora no relógio do local do acidente. Um
        # timestamp comum seria deslocado pelo fuso de quem lê a tabela.
        .withColumn(
            "occurred_at_local",
            F.make_timestamp_ntz(
                F.year("occurred_date"),
                F.month("occurred_date"),
                F.dayofmonth("occurred_date"),
                "occurred_hour",
                F.coalesce("occurred_minute", F.lit(0)),
                F.lit(0),
            ),
        )
        # Gravidade pela contagem de vítimas, que é mais estável entre anos do
        # que o texto de classificacao_acidente.
        .withColumn(
            "severity",
            F.when(F.col("mortos") > 0, "fatal")
            .when(F.col("feridos_graves") > 0, "grave")
            .when((F.col("feridos_leves") > 0) | (F.col("feridos") > 0), "leve")
            .otherwise("sem_vitima"),
        )
    )


def deduplicate(df: DataFrame) -> DataFrame:
    """Um registro por acidente: vale o do arquivo mais recente.

    A PRF republica arquivos com correções, e uma ocorrência pode aparecer em
    mais de um arquivo anual.
    """
    newest_first = Window.partitionBy("accident_id").orderBy(
        F.col("_source_year").desc(), F.col("_ingested_at").desc(), F.col("_source_file").desc()
    )
    return df.withColumn("_rn", F.row_number().over(newest_first)).where("_rn = 1").drop("_rn")


def build_silver(bronze: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Devolve ``(accidents, quarantine)``."""
    parsed = parse_accidents(bronze)
    rejected = parsed.where(F.size("_reject_reasons") > 0)
    valid = parsed.where(F.size("_reject_reasons") == 0).drop("_reject_reasons")
    return enrich(deduplicate(valid)), rejected
