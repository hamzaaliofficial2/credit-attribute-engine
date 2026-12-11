"""A second, independent implementation of the catalog in plain pandas, written attribute by
attribute (not generated from the YAML). The parity test runs both on the same consumers and
archive; a compiler bug, a SQL NULL-handling surprise or a YAML typo shows up as a mismatch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def view(reports: pd.DataFrame, archive: int, mode: str = "pit") -> pd.DataFrame:
    r = reports[reports["month"] <= archive]
    if mode == "pit":
        r = r[r["received_month"] <= archive]
    r = r.sort_values(["version", "received_month"]).drop_duplicates(["tradeline_id", "month"], keep="last")
    r = r.assign(lookback=archive - r["month"])
    return r.assign(is_latest=r["month"] == r.groupby("tradeline_id")["month"].transform("max"))


def _monthly(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.groupby(["consumer_id", "lookback"])[col].sum().reset_index()


def compute(tm: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=pd.Index(np.sort(tm["consumer_id"].unique()), name="consumer_id"))
    latest = tm[tm["is_latest"]]
    cards = tm[tm["product"] == "card"]

    out["open_trades__v1"] = latest[latest["status"] == "open"].groupby("consumer_id")["tradeline_id"].nunique()
    out["oldest_trade_months__v1"] = (latest["lookback"] + latest["month"] - latest["open_month"]).groupby(latest["consumer_id"]).max()

    def ratio(df, num, den):
        g = df.groupby("consumer_id")[[num, den]].sum()
        return g[num] / g[den].replace(0, np.nan)

    lc = latest[latest["product"] == "card"]
    out["rev_util__v1"] = ratio(lc, "balance", "credit_limit")
    out["rev_util__v2"] = ratio(lc[(lc["status"] == "open") & (lc["lookback"] < 3)], "balance", "credit_limit")

    c6 = cards[cards["lookback"] < 6].groupby(["consumer_id", "lookback"])[["balance", "credit_limit"]].sum()
    out["rev_util_max_6m__v1"] = (c6["balance"] / c6["credit_limit"].replace(0, np.nan)).groupby("consumer_id").max()

    m = _monthly(cards[cards["lookback"] < 12], "balance").assign(x=lambda d: -d["lookback"])

    def slope(g):
        if len(g) < 2:
            return np.nan
        x, y = g["x"].to_numpy(float), g["balance"].to_numpy(float)
        vx = (x * x).mean() - x.mean() ** 2
        return np.nan if vx == 0 else ((x * y).mean() - x.mean() * y.mean()) / vx
    out["rev_bal_slope_12m__v1"] = m.groupby("consumer_id")[["x", "balance"]].apply(slope)

    t = cards[(cards["lookback"] < 12) & (cards["balance"] > 0)]
    out["transactor_share_12m__v1"] = (20 * t["actual_payment"] >= 19 * t["balance"]).astype(float).groupby(t["consumer_id"]).mean()

    p = tm[(tm["lookback"] < 6) & (tm["scheduled_payment"] > 0)]
    out["pay_ratio_6m__v1"] = ratio(p, "actual_payment", "scheduled_payment")

    inst = _monthly(tm[tm["product"].isin(["auto", "installment", "student"]) & (tm["lookback"] <= 12)], "balance")
    inst["lo"] = inst.groupby("consumer_id")["lookback"].transform("min")
    now = inst[inst["lookback"] == inst["lo"]].set_index("consumer_id")["balance"]
    then = inst[inst["lookback"] == inst["lo"] + 11].set_index("consumer_id")["balance"]
    out["inst_paydown_12m__v1"] = -(now - then) / then.replace(0, np.nan)

    d12 = tm[(tm["lookback"] < 12) & (tm["bucket"] >= 1)]
    out["dq30_trades_12m__v1"] = d12.groupby("consumer_id")["tradeline_id"].nunique()
    out["worst_bucket_24m__v1"] = tm[tm["lookback"] < 24].groupby("consumer_id")["bucket"].max()
    out["worst_bucket_24m__v1"] = out["worst_bucket_24m__v1"].fillna(0)
    out["months_since_dq__v1"] = tm[tm["bucket"] >= 1].groupby("consumer_id")["lookback"].min()
    out["months_since_dq__v1"] = out["months_since_dq__v1"].fillna(99)
    lo = latest[latest["status"] == "open"]
    out["total_balance__v1"] = lo.groupby("consumer_id")["balance"].sum()
    return out.astype(float).reset_index()
