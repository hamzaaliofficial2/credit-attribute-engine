"""Compute the catalog for one archive month, point-in-time or from current data."""

from __future__ import annotations

import time

from . import compiler, lake


def compute(spark, archive: int, mode: str = "pit", catalog: compiler.Catalog | None = None, lake_path=lake.LAKE):
    """Spark DataFrame: consumer_id + one column per catalog attribute, plus archive and mode."""
    from pyspark.sql import functions as F

    cat = catalog or compiler.load()
    compiler.base_view(spark, lake.view(spark, archive, mode, lake_path), archive)
    return (spark.sql(compiler.compile_sql(cat))
            .withColumn("archive", F.lit(archive)).withColumn("mode", F.lit(mode))
            .withColumn("catalog_version", F.lit(cat.version)))


def materialise(spark, archives: list[int], modes=("pit",), out=lake.LAKE / "attributes", catalog=None) -> list[dict]:
    """Write attributes to a Delta table partitioned by (mode, archive); re-running an archive replaces it."""
    stats = []
    for mode in modes:
        for a in archives:
            t0 = time.perf_counter()
            df = compute(spark, a, mode, catalog)
            (df.write.format("delta").mode("overwrite").option("partitionOverwriteMode", "dynamic")
             .partitionBy("mode", "archive").save(str(out)))
            stats.append({"archive": lake.month_label(a), "mode": mode, "seconds": round(time.perf_counter() - t0, 1)})
    return stats


def read(spark, archive: int, mode: str = "pit", path=lake.LAKE / "attributes"):
    return spark.read.format("delta").load(str(path)).where(f"archive = {archive} AND mode = '{mode}'")
