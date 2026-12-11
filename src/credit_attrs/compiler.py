"""Compile the attribute catalog (YAML) to one Spark SQL query.

The query runs over a temp view ``tm`` (tradeline-months of one archive, ``lake.view``) and
returns one row per consumer with a column ``<name>__v<version>`` per attribute. Every attribute
becomes a CTE grouped by consumer (two-level CTEs for the per-month aggregations), left-joined
onto the consumer list so a consumer without qualifying rows gets the attribute's default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CATALOG = Path(os.environ.get("CREDIT_ATTRS_CATALOG", Path(__file__).resolve().parents[2] / "catalog" / "attributes.yaml"))
AGGS = {"count_distinct", "sum", "max", "min", "avg", "ratio", "monthly_max_ratio", "slope", "change_ratio"}


@dataclass(frozen=True)
class Attribute:
    name: str
    version: int
    description: str
    where: str
    agg: str
    expr: str | None = None
    numerator: str | None = None
    denominator: str | None = None
    span: int | None = None
    default: float | None = None

    @property
    def column(self) -> str:
        return f"{self.name}__v{self.version}"


@dataclass
class Catalog:
    version: str
    attributes: list[Attribute] = field(default_factory=list)

    def select(self, columns: list[str] | None = None) -> Catalog:
        if columns is None:
            return self
        missing = set(columns) - {a.column for a in self.attributes}
        if missing:
            raise KeyError(f"not in catalog {self.version}: {sorted(missing)}")
        return Catalog(self.version, [a for a in self.attributes if a.column in columns])


def load(path: str | Path = CATALOG) -> Catalog:
    raw = yaml.safe_load(Path(path).read_text())
    attrs = [Attribute(**a) for a in raw["attributes"]]
    seen = set()
    for a in attrs:
        if a.agg not in AGGS:
            raise ValueError(f"{a.column}: unknown agg {a.agg}")
        if a.column in seen:
            raise ValueError(f"{a.column} defined twice: a changed definition needs a new version")
        seen.add(a.column)
        if a.agg in ("ratio", "monthly_max_ratio") and not (a.numerator and a.denominator):
            raise ValueError(f"{a.column}: {a.agg} needs numerator and denominator")
        if a.agg not in ("ratio", "monthly_max_ratio") and not a.expr:
            raise ValueError(f"{a.column}: {a.agg} needs expr")
        if a.agg == "change_ratio" and not a.span:
            raise ValueError(f"{a.column}: change_ratio needs span")
    return Catalog(str(raw["catalog_version"]), attrs)


def _cte(a: Attribute, i: int) -> str:
    src = f"SELECT * FROM tm WHERE {a.where}"
    v = "v"
    if a.agg in ("count_distinct", "sum", "max", "min", "avg"):
        # cast *before* aggregating: AVG over SQL DECIMAL literals (1.0 / 0.0) is computed in DECIMAL and
        # rounded to 5 places, so it would not match the same attribute computed in floating point
        fn = "COUNT(DISTINCT {})" if a.agg == "count_distinct" else a.agg.upper() + "(CAST({} AS DOUBLE))"
        return f"a{i} AS (SELECT consumer_id, CAST({fn.format(a.expr)} AS DOUBLE) AS {v} FROM ({src}) GROUP BY consumer_id)"
    if a.agg == "ratio":
        return (f"a{i} AS (SELECT consumer_id, SUM(CAST({a.numerator} AS DOUBLE)) / NULLIF(SUM(CAST({a.denominator} AS DOUBLE)), 0) AS {v} "
                f"FROM ({src}) GROUP BY consumer_id)")
    if a.agg == "monthly_max_ratio":
        return (f"a{i} AS (SELECT consumer_id, MAX(r) AS {v} FROM (SELECT consumer_id, lookback, "
                f"SUM(CAST({a.numerator} AS DOUBLE)) / NULLIF(SUM(CAST({a.denominator} AS DOUBLE)), 0) AS r FROM ({src}) GROUP BY consumer_id, lookback) "
                f"GROUP BY consumer_id)")
    if a.agg == "slope":
        # OLS slope of y on x = -lookback; needs at least two months
        return (f"a{i} AS (SELECT consumer_id, CASE WHEN COUNT(*) >= 2 THEN "
                f"(AVG(x * y) - AVG(x) * AVG(y)) / NULLIF(AVG(x * x) - AVG(x) * AVG(x), 0) END AS {v} FROM ("
                f"SELECT consumer_id, CAST(-lookback AS DOUBLE) AS x, SUM(CAST({a.expr} AS DOUBLE)) AS y FROM ({src}) GROUP BY consumer_id, lookback) "
                f"GROUP BY consumer_id)")
    if a.agg == "change_ratio":
        return (f"a{i} AS (SELECT consumer_id, (MAX(CASE WHEN lookback = lo THEN y END) - MAX(CASE WHEN lookback = lo + {a.span} "
                f"THEN y END)) / NULLIF(MAX(CASE WHEN lookback = lo + {a.span} THEN y END), 0) * -1 AS {v} FROM ("
                f"SELECT consumer_id, lookback, y, MIN(lookback) OVER (PARTITION BY consumer_id) AS lo FROM ("
                f"SELECT consumer_id, lookback, SUM(CAST({a.expr} AS DOUBLE)) AS y FROM ({src}) GROUP BY consumer_id, lookback)) "
                f"GROUP BY consumer_id)")
    raise ValueError(a.agg)


def compile_sql(cat: Catalog) -> str:
    """One query: base view with lookback/is_latest, one CTE per attribute, joined on consumer."""
    ctes = [_cte(a, i) for i, a in enumerate(cat.attributes)]
    cols = [f"COALESCE(a{i}.v, {a.default})" if a.default is not None else f"a{i}.v" for i, a in enumerate(cat.attributes)]
    select = ",\n  ".join(f"{c} AS {a.column}" for c, a in zip(cols, cat.attributes, strict=True))
    joins = "\n".join(f"LEFT JOIN a{i} ON a{i}.consumer_id = c.consumer_id" for i in range(len(cat.attributes)))
    return (
        "WITH c AS (SELECT DISTINCT consumer_id FROM tm),\n" + ",\n".join(ctes) +
        f"\nSELECT c.consumer_id,\n  {select}\nFROM c\n{joins}"
    )


def base_view(spark, df, archive: int) -> None:
    """Register ``tm``: the archive's tradeline-months with lookback and is_latest."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy("tradeline_id")
    (df.withColumn("lookback", F.lit(archive) - F.col("month"))
       .withColumn("is_latest", F.col("month") == F.max("month").over(w))
       .createOrReplaceTempView("tm"))
