"""A synthetic credit bureau: consumers, tradelines, and the monthly reports furnishers send about them.

What makes it a bureau rather than a loan table is *when* each fact became known:

* every tradeline month (balance, limit, payment, delinquency bucket) is reported in a later month
  (``received_month``): usually the next one, sometimes two or three months late;
* **restatements**: when a tradeline charges off, some furnishers re-send the prior six months with
  the delinquency they had under-reported at the time (version 2). The bureau's *current* data
  therefore shows defaulters as having been worse earlier than anyone could have seen then;
* **dispute corrections**: a small share of reported delinquencies is later corrected to current.

Behaviour (what makes trended attributes worth computing):
* each consumer has a latent risk and may enter a *distress* episode (job loss, medical). During
  distress, revolving utilisation climbs and payments fall to the minimum, months before delinquency;
* delinquency is a per-tradeline bucket chain (current, 30, 60, ... 180 = charge-off) whose roll
  rates rise with risk, distress and a macro cycle;
* revolvers vs transactors: transactors pay the statement in full; that habit is a strong signal.

Output: ``data/reports.parquet`` (one row per tradeline-month-version) and ``data/consumers.parquet``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = pd.period_range("2019-01", "2024-12", freq="M")
PRODUCTS = {"card": 0.45, "auto": 0.15, "installment": 0.2, "mortgage": 0.1, "student": 0.1}


def _macro(n: int) -> np.ndarray:
    """A downturn in 2020 (sharp, short) and a slower one across 2023."""
    t = np.arange(n)
    return 1.0 + 0.9 * np.exp(-0.5 * ((t - 16) / 2.5) ** 2) + 0.45 * np.exp(-0.5 * ((t - 54) / 6) ** 2)


def generate(n_consumers: int = 50_000, seed: int = 7, out: str | Path = "data") -> dict:
    rng = np.random.default_rng(seed)
    T = len(MONTHS)
    macro = _macro(T)

    # consumers ------------------------------------------------------------------------------
    risk = rng.beta(1.3, 9.0, n_consumers)                                 # mean ~0.13
    transactor = rng.random(n_consumers) < np.clip(0.65 - 2.2 * risk, 0.05, 0.8)
    distress_start = np.where(rng.random(n_consumers) < 0.12 + 0.8 * risk, rng.integers(0, T, n_consumers), 10**6)
    distress_len = rng.integers(6, 20, n_consumers)

    # tradelines -----------------------------------------------------------------------------
    n_trades = rng.integers(1, 8, n_consumers)
    cons = np.repeat(np.arange(n_consumers), n_trades)
    N = len(cons)
    product = rng.choice(list(PRODUCTS), N, p=list(PRODUCTS.values()))
    opened = rng.integers(-60, T - 3, N)                                   # months relative to 2019-01
    term = np.select([product == "auto", product == "installment", product == "mortgage", product == "student"],
                     [rng.choice([48, 60, 72], N), rng.choice([24, 36, 60], N), np.full(N, 360), np.full(N, 120)], 0)
    amount = np.select([product == "card", product == "auto", product == "installment", product == "mortgage"],
                       [rng.choice([1000, 2500, 5000, 10000, 20000], N), rng.uniform(12e3, 45e3, N),
                        rng.uniform(2e3, 20e3, N), rng.uniform(1e5, 6e5, N)], rng.uniform(8e3, 6e4, N)).round(-2)
    rate = np.select([product == "card", product == "auto", product == "installment", product == "mortgage"],
                     [0.22, 0.07, 0.11, 0.045], 0.055) / 12
    sched = np.where(product == "card", 0.0, amount * rate / (1 - (1 + rate) ** -np.maximum(term, 1)))
    furnisher_lenient = rng.random(N) < 0.5                                # restates on charge-off
    is_card = product == "card"
    r_c = risk[cons]

    # state
    bucket = np.zeros(N, dtype=np.int8)
    util = np.clip(rng.beta(2, 5, N) + 0.5 * r_c - 0.25 * transactor[cons], 0.01, 0.95)
    closed = np.zeros(N, dtype=bool)
    chargeoff_month = np.full(N, -1)
    rows = []
    for t in range(T):
        active = (opened <= t) & ~closed
        age = t - opened
        in_distress = (t >= distress_start[cons]) & (t < distress_start[cons] + distress_len[cons])
        lead = (t >= distress_start[cons] - 6) & (t < distress_start[cons])   # utilisation climbs before trouble
        # revolving utilisation: AR(1) toward a target that rises in (and just before) distress
        target = np.clip(0.15 + 0.6 * r_c - 0.2 * transactor[cons] + 0.35 * in_distress + 0.2 * lead, 0.01, 0.98)
        util = np.clip(0.8 * util + 0.2 * target + rng.normal(0, 0.04, N), 0.0, 1.0)
        # delinquency chain
        p_enter = np.clip(0.004 + 0.05 * r_c * macro[t] + 0.06 * in_distress, 0, 0.5)
        p_roll = np.clip(0.35 + 1.2 * r_c + 0.25 * in_distress, 0, 0.92)
        p_cure = np.clip(0.45 - 1.0 * r_c - 0.25 * in_distress, 0.03, 0.9)
        u = rng.random(N)
        nb = bucket.copy()
        cur0 = bucket == 0
        nb[cur0 & (u < p_enter)] = 1
        dq = (bucket > 0) & (bucket < 6)
        roll = dq & (u < p_roll)
        cure = dq & ~roll & (u < p_roll + p_cure)
        nb[roll] = bucket[roll] + 1
        nb[cure] = 0
        bucket = np.where(active, nb, bucket)
        new_co = active & (bucket == 6) & (chargeoff_month < 0)
        chargeoff_month[new_co] = t
        # balances and payments
        limit = np.where(is_card, amount, np.nan)
        bal_rev = util * amount
        k = np.maximum(age, 0)
        with np.errstate(divide="ignore", invalid="ignore"):          # cards have term 0: masked below
            bal_inst = np.where(k < term, amount * ((1 + rate) ** term - (1 + rate) ** k) / ((1 + rate) ** term - 1), 0.0)
        balance = np.where(is_card, bal_rev, bal_inst) * (1 + 0.03 * bucket)
        min_pay = np.maximum(25.0, 0.03 * bal_rev)
        pays_full = transactor[cons] & ~in_distress
        pay_card = np.where(pays_full, bal_rev, np.where(in_distress, min_pay, min_pay * rng.uniform(1, 3, N)))
        sched_t = np.where(is_card, min_pay, sched)
        actual = np.where(bucket > 0, 0.0, np.where(is_card, pay_card, sched))
        paid_off = ~is_card & (k >= term)
        closed |= active & (paid_off | (bucket == 6))
        keep = np.flatnonzero(active)
        rows.append(pd.DataFrame({
            "tradeline_id": keep, "consumer_id": cons[keep], "product": product[keep], "month": t,
            "open_month": opened[keep], "credit_limit": limit[keep].round(0), "original_amount": amount[keep],
            "balance": balance[keep].round(0),
            "scheduled_payment": sched_t[keep].round(0), "actual_payment": actual[keep].round(0),
            "bucket": bucket[keep], "status": np.where(paid_off[keep], "paid", np.where(bucket[keep] == 6, "chargeoff", "open")),
        }))
    true = pd.concat(rows, ignore_index=True)

    # what was reported, and when ---------------------------------------------------------------
    n = len(true)
    late = rng.choice([1, 2, 3], n, p=[0.95, 0.04, 0.01])
    rep = true.assign(version=1, received_month=true["month"] + late)
    # lenient furnishers under-report delinquency by one bucket while the account is still open
    co = pd.Series(chargeoff_month)
    lenient = furnisher_lenient[rep["tradeline_id"]] & (rep["bucket"].between(1, 5))
    rep.loc[lenient, "bucket"] = rep.loc[lenient, "bucket"] - 1
    # ...and restate the six months before a charge-off once it happens
    co_t = co.to_numpy()[true["tradeline_id"]]
    restate = (furnisher_lenient[true["tradeline_id"]] & (co_t >= 0) & (true["month"] >= co_t - 6) & (true["month"] < co_t)
               & (true["bucket"] != rep["bucket"])).to_numpy()
    v2 = true[restate].assign(version=2, received_month=co_t[restate] + 1)
    # dispute corrections: some reported delinquencies on accounts that never charge off become current
    disp = ((rep["bucket"] > 0) & (co_t < 0) & (rng.random(n) < 0.015)).to_numpy()
    v3 = rep[disp].assign(version=2, bucket=0, received_month=rep.loc[disp, "received_month"] + rng.integers(1, 5, disp.sum()))
    reports = pd.concat([rep, v2, v3], ignore_index=True)
    reports = reports[reports["received_month"] < T + 3]
    for c in ("month", "open_month", "received_month"):
        reports[c] = reports[c].astype(np.int16)
    reports["bucket"] = reports["bucket"].astype(np.int8)

    consumers = pd.DataFrame({"consumer_id": np.arange(n_consumers), "risk": risk, "transactor": transactor,
                              "distress_start": np.where(distress_start < 10**6, distress_start, -1)})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reports.to_parquet(out / "reports.parquet", index=False)
    consumers.to_parquet(out / "consumers.parquet", index=False)
    return {"consumers": n_consumers, "tradelines": N, "tradeline_months": n, "reports": len(reports),
            "late_reports": int((late > 1).sum()), "restated": int(restate.sum()), "dispute_corrections": int(disp.sum()),
            "charged_off_tradelines": int((chargeoff_month >= 0).sum())}
