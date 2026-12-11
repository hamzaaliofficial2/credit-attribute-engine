"""Benchmark behind the README. Needs ``data/reports.parquet`` and the Delta archive (``credit-attrs load``).

1. Parity: the compiled Spark SQL vs the independent pandas implementation, every attribute, on a
   sample of consumers, point-in-time and latest.
2. Leakage: attributes as the bureau held them at each archive month end (Delta time travel) vs
   recomputed from today's data, which includes reports that arrived later, restatements sent at
   charge-off, and dispute corrections. Which attributes differ, and for whom.
3. Backtest: a scorecard trained and tested on each version of the attributes. The leaky backtest's
   AUC vs the AUC the same model really gets on the attributes available at decision time.
4. Drift: PSI of every attribute across quarterly archives vs a 2021-06 reference, and what the
   rev_util v1 -> v2 definition change does to the distribution.
5. Cost: Spark seconds per archive; a point lookup on the attribute table before/after OPTIMIZE ZORDER.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import attributes, compiler, lake, reference

TRAIN = (29, 35)            # 2021-06, 2021-12
TEST = (47, 53)             # 2022-12, 2023-06 (outcomes observed through 2024-06)
DRIFT = tuple(range(27, 72, 3))  # quarterly 2021-04 .. 2024-10
REF_ARCHIVE = 29
HORIZON = 12
ATTR_PATH = lake.LAKE / "attributes"


def outcomes(reports: pd.DataFrame, archive: int) -> pd.DataFrame:
    """Population and target for a decision at ``archive``.

    Population: consumers with an open tradeline reported in the 3 months before the archive and
    nothing 90+ days past due in the point-in-time view. Target: any tradeline reaches 90+ dpd in
    the 12 months after, as the bureau knows it today (final data).
    """
    pit = reference.view(reports, archive, "pit")
    recent = pit[(pit["lookback"] <= 3) & (pit["status"] == "open")]
    bad_now = pit[(pit["lookback"] <= 3) & (pit["bucket"] >= 3)]["consumer_id"].unique()
    pop = np.setdiff1d(recent["consumer_id"].unique(), bad_now)
    fut = reports[(reports["month"] > archive) & (reports["month"] <= archive + HORIZON)]
    fut = fut.sort_values(["version", "received_month"]).drop_duplicates(["tradeline_id", "month"], keep="last")
    bad = set(fut.loc[fut["bucket"] >= 3, "consumer_id"])
    return pd.DataFrame({"consumer_id": pop, "bad": np.isin(pop, list(bad)).astype(int)})


def ks(y, p) -> float:
    o = np.argsort(p)
    y = np.asarray(y)[o]
    return float(np.max(np.abs(np.cumsum(y) / y.sum() - np.cumsum(1 - y) / (1 - y).sum())))


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = ref.dropna(), cur.dropna()
    if ref.nunique() < 2 or cur.empty:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def parity(spark, reports: pd.DataFrame, archive: int = 41, every: int = 25) -> dict:
    out = {}
    ids = reports["consumer_id"].unique()
    sample = reports[reports["consumer_id"].isin(ids[ids % every == 0])]
    for mode in ("pit", "latest"):
        sp = (attributes.compute(spark, archive, mode).where(f"consumer_id % {every} = 0").toPandas()
              .set_index("consumer_id").sort_index())
        ref = reference.compute(reference.view(sample, archive, mode)).set_index("consumer_id").reindex(sp.index)
        cols = [a.column for a in compiler.load().attributes]
        mism = {c: int((~np.isclose(sp[c].astype(float), ref[c], rtol=1e-9, atol=1e-6, equal_nan=True)).sum()) for c in cols}
        out[mode] = {"consumers": len(sp), "attributes": len(cols), "mismatched_values": sum(mism.values()),
                     "by_attribute": {k: v for k, v in mism.items() if v}}
    return out


def _frame(spark, archive: int, mode: str) -> pd.DataFrame:
    return attributes.read(spark, archive, mode, ATTR_PATH).toPandas()


def main(out: str = "reports/bench.json") -> dict:
    from .spark import session

    t0 = time.perf_counter()
    spark = session()
    reports = pd.read_parquet("data/reports.parquet")
    cat = compiler.load()
    cols = [a.column for a in cat.attributes]
    report: dict = {"catalog_version": cat.version, "attributes": cols,
                    "data": {"reports": len(reports), "consumers": int(reports["consumer_id"].nunique()),
                             "tradelines": int(reports["tradeline_id"].nunique()),
                             "late_reports": int((reports["received_month"] - reports["month"] > 1).sum()),
                             "second_versions": int((reports["version"] == 2).sum())}}

    report["parity"] = parity(spark, reports)

    # materialise attributes: point-in-time for every archive used, latest for the backtest ones
    t = time.perf_counter()
    pit_archives = sorted(set(TRAIN) | set(TEST) | set(DRIFT))
    timing = attributes.materialise(spark, pit_archives, ("pit",), ATTR_PATH)
    timing += attributes.materialise(spark, sorted(set(TRAIN) | set(TEST)), ("latest",), ATTR_PATH)
    report["compute"] = {"runs": len(timing), "total_seconds": round(time.perf_counter() - t, 1),
                         "median_seconds_per_archive": float(np.median([x["seconds"] for x in timing]))}

    # leakage: how attributes differ, for future-bad vs future-good consumers
    leak = {}
    for a in TEST:
        y = outcomes(reports, a).set_index("consumer_id")
        p = _frame(spark, a, "pit").set_index("consumer_id").reindex(y.index)
        lt = _frame(spark, a, "latest").set_index("consumer_id").reindex(y.index)
        rows = {}
        for c in cols:
            diff = ~np.isclose(p[c].astype(float), lt[c].astype(float), equal_nan=True)
            rows[c] = {"share_differs_bad": round(float(diff[y["bad"] == 1].mean()), 4),
                       "share_differs_good": round(float(diff[y["bad"] == 0].mean()), 4)}
        leak[lake.month_label(a)] = {"population": len(y), "bad_rate": round(float(y["bad"].mean()), 4), "by_attribute": rows}
    report["leakage"] = leak

    # backtest
    def xy(archives, mode):
        fr = []
        for a in archives:
            y = outcomes(reports, a)
            fr.append(y.merge(_frame(spark, a, mode), on="consumer_id", how="left"))
        d = pd.concat(fr, ignore_index=True)
        return d[cols].astype(float), d["bad"].to_numpy()

    models, bt = {}, {}
    for mode in ("pit", "latest"):
        X, y = xy(TRAIN, mode)
        models[mode] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                      random_state=0).fit(X, y)
    for a in TEST:
        Xp, yp = xy([a], "pit")
        Xl, yl = xy([a], "latest")
        row = {}
        for name, (m, X, y) in {"pit_model_on_pit": ("pit", Xp, yp), "latest_model_on_latest": ("latest", Xl, yl),
                                "latest_model_on_pit": ("latest", Xp, yp)}.items():
            s = models[m].predict_proba(X)[:, 1]
            row[name] = {"auc": round(roc_auc_score(y, s), 4), "ks": round(ks(y, s), 4)}
        bt[lake.month_label(a)] = row
    report["backtest"] = {"train_archives": [lake.month_label(a) for a in TRAIN], "horizon_months": HORIZON,
                          "by_test_archive": bt}

    # drift
    ref = _frame(spark, REF_ARCHIVE, "pit")
    drift = {}
    for a in DRIFT:
        cur = _frame(spark, a, "pit")
        drift[lake.month_label(a)] = {c: round(psi(ref[c].astype(float), cur[c].astype(float)), 4) for c in cols}
    report["drift_psi_vs_2021_06"] = drift
    v = _frame(spark, TEST[-1], "pit")
    report["definition_change"] = {"archive": lake.month_label(TEST[-1]),
                                   "psi_rev_util_v1_to_v2": round(psi(v["rev_util__v1"].astype(float), v["rev_util__v2"].astype(float)), 4),
                                   "consumers_with_v1_only": int((v["rev_util__v1"].notna() & v["rev_util__v2"].isna()).sum())}

    # point lookup before/after OPTIMIZE ZORDER BY consumer_id
    def lookup() -> float:
        ts = []
        for cid in (17, 20011, 33333, 49998, 1234):
            t1 = time.perf_counter()
            spark.read.format("delta").load(str(ATTR_PATH)).where(f"consumer_id = {cid} AND mode = 'pit'").collect()
            ts.append(time.perf_counter() - t1)
        return round(float(np.median(ts)), 3)

    files_before = spark.read.format("delta").load(str(ATTR_PATH)).inputFiles()
    before = lookup()
    spark.sql(f"OPTIMIZE delta.`{ATTR_PATH.resolve()}` ZORDER BY (consumer_id)")
    files_after = spark.read.format("delta").load(str(ATTR_PATH)).inputFiles()
    report["lookup"] = {"files_before": len(files_before), "files_after": len(files_after),
                        "median_seconds_before": before, "median_seconds_after": lookup()}
    report["bench_seconds"] = round(time.perf_counter() - t0, 1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, default=str))
    return report
