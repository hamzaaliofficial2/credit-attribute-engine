"""The bureau archive as a Delta table: one commit per month of arrivals.

``bureau_reports`` is append-only and partitioned by ``received_month``. Commit k holds everything
the bureau received in archive month k, so Delta time travel to that commit *is* the bureau as it
stood at that month end: late reports not yet in, restatements not yet sent. ``archive_log`` maps
archive month -> Delta version, so callers ask for a business date, never a version number.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .generate import MONTHS

LAKE = Path("data/lake")
REPORTS = LAKE / "bureau_reports"
LOG = LAKE / "archive_log.parquet"
FIRST_ARCHIVE = 24            # 2021-01: everything received up to then goes in the first commit


def month_index(label: str) -> int:
    return MONTHS.get_loc(pd.Period(label, freq="M"))


def month_label(t: int) -> str:
    return str(MONTHS[0] + int(t))


def load(spark, reports: str | Path = "data/reports.parquet", lake: Path = LAKE, first: int = FIRST_ARCHIVE) -> dict:
    """(Re)build the table: an initial commit, then one append per later archive month."""
    import shutil

    from delta.tables import DeltaTable

    path = lake / "bureau_reports"
    shutil.rmtree(path, ignore_errors=True)
    df = spark.read.parquet(str(reports))
    last = int(df.agg({"received_month": "max"}).first()[0])
    log = []
    for a in range(first, last + 1):
        batch = df.where(f"received_month <= {a}") if a == first else df.where(f"received_month = {a}")
        (batch.write.format("delta").mode("append").partitionBy("received_month")
         .option("userMetadata", f"archive={month_label(a)}").save(str(path)))
        v = DeltaTable.forPath(spark, str(path)).history(1).select("version").first()[0]
        log.append({"archive": a, "label": month_label(a), "delta_version": int(v)})
    pd.DataFrame(log).to_parquet(lake / "archive_log.parquet", index=False)
    return {"commits": len(log), "first": log[0], "last": log[-1]}


def version_for(archive: int, lake: Path = LAKE) -> int:
    log = pd.read_parquet(lake / "archive_log.parquet")
    hit = log[log["archive"] <= archive]
    if hit.empty:
        raise ValueError(f"no archive at or before {month_label(archive)}")
    return int(hit["delta_version"].iloc[-1])


def view(spark, archive: int, mode: str = "pit", lake: Path = LAKE):
    """Tradeline-months for months <= ``archive``, latest version of each.

    ``pit``: as the bureau held them at the archive month end (Delta time travel);
    ``latest``: as the bureau holds them now: later arrivals, restatements and corrections included.
    """
    reader = spark.read.format("delta")
    if mode == "pit":
        reader = reader.option("versionAsOf", version_for(archive, lake))
    elif mode != "latest":
        raise ValueError(mode)
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    df = reader.load(str(lake / "bureau_reports")).where(f"month <= {archive}")
    w = Window.partitionBy("tradeline_id", "month").orderBy(F.desc("version"), F.desc("received_month"))
    return df.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")
