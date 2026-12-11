"""Attribute serving (port 8630). Reads the Delta tables with delta-rs: no JVM in the serving path.

* ``GET /catalog``                                     - attribute definitions and versions
* ``GET /consumers/{id}/attributes?archive=YYYY-MM``   - point-in-time attributes for a decision date
* ``GET /consumers/{id}/tradelines?archive=YYYY-MM``   - the tradeline-months those attributes came from,
                                                          as the bureau held them then (Delta time travel)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pyarrow.compute as pc
from deltalake import DeltaTable
from fastapi import FastAPI, HTTPException, Query

from . import compiler
from .lake import month_index, month_label

LAKE = Path(os.environ.get("CREDIT_ATTRS_LAKE", "data/lake"))
app = FastAPI(title="credit-attribute-engine", version="0.1.0")


def _archive(label: str) -> int:
    try:
        return month_index(label)
    except (KeyError, ValueError) as e:
        raise HTTPException(422, "archive must be YYYY-MM within 2019-01..2024-12") from e


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "attributes": (LAKE / "attributes" / "_delta_log").exists()}


@app.get("/catalog")
def catalog() -> dict:
    cat = compiler.load()
    return {"catalog_version": cat.version,
            "attributes": [{"column": a.column, "name": a.name, "version": a.version, "description": a.description}
                           for a in cat.attributes]}


@app.get("/consumers/{consumer_id}/attributes")
def consumer_attributes(consumer_id: int, archive: str = Query(..., pattern=r"^\d{4}-\d{2}$")) -> dict:
    a = _archive(archive)
    path = LAKE / "attributes"
    if not (path / "_delta_log").exists():
        raise HTTPException(503, "attributes not materialised: run `credit-attrs bench` or `credit-attrs compute`")
    t = DeltaTable(str(path)).to_pyarrow_dataset()
    rows = t.to_table(filter=(pc.field("mode") == "pit") & (pc.field("archive") == a) & (pc.field("consumer_id") == consumer_id))
    if rows.num_rows == 0:
        raise HTTPException(404, "no attributes for that consumer and archive")
    rec = _clean(rows.to_pylist()[0])
    return {"consumer_id": consumer_id, "archive": archive, "catalog_version": rec.pop("catalog_version"),
            "attributes": {k: v for k, v in rec.items() if "__v" in k}}


@app.get("/consumers/{consumer_id}/tradelines")
def consumer_tradelines(consumer_id: int, archive: str = Query(..., pattern=r"^\d{4}-\d{2}$"),
                        months: int = Query(12, ge=1, le=48)) -> dict:
    import pandas as pd

    a = _archive(archive)
    log = pd.read_parquet(LAKE / "archive_log.parquet")
    hit = log[log["archive"] <= a]
    if hit.empty:
        raise HTTPException(404, f"the first archive is {month_label(int(log['archive'].min()))}")
    dt = DeltaTable(str(LAKE / "bureau_reports"), version=int(hit["delta_version"].iloc[-1]))
    df = dt.to_pyarrow_dataset().to_table(
        filter=(pc.field("consumer_id") == consumer_id) & (pc.field("month") <= a) & (pc.field("month") > a - months)).to_pandas()
    if df.empty:
        raise HTTPException(404, "no tradelines for that consumer in that window")
    df = df.sort_values(["version", "received_month"]).drop_duplicates(["tradeline_id", "month"], keep="last")
    df["month"] = df["month"].map(month_label)
    cols = ["tradeline_id", "product", "month", "balance", "credit_limit", "actual_payment", "bucket", "status", "version"]
    return {"consumer_id": consumer_id, "archive": archive, "delta_version": int(hit["delta_version"].iloc[-1]),
            "tradeline_months": json.loads(df[cols].sort_values(["tradeline_id", "month"]).to_json(orient="records"))}
