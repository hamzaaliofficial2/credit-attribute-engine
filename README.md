# credit-attribute-engine

A versioned credit-attribute catalog, compiled to Spark SQL over a Delta Lake bureau archive. The attributes are computed **as the bureau held the data on the decision date**: Delta time travel, one commit per archive month. The bench shows what happens to a scorecard when that is not done.

The core problem is that bureau data is restated. Three things change the record after the fact:
- **Late reports:** furnishers report each month's balance and delinquency a month or more later.
- **Restatements:** when a tradeline charges off, some furnishers re-send the prior six months with the delinquency they had under-reported.
- **Dispute corrections:** these rewrite history the other way.

Attributes recomputed from *today's* data therefore see defaulters as worse, earlier, than anyone could have known. A model backtested on them looks better than it will ever perform.

## What is here

```
catalog/attributes.yaml ──► compiler.py ──► Spark SQL (one CTE chain per archive)
                                  │
reports.parquet ──► lake.py ──► Delta table bureau_reports
                                (append-only, partitioned by received_month,
                                 one commit per archive month, archive_log: month -> version)
                                  │
                 view(archive, "pit")    = time travel to that month's commit
                 view(archive, "latest") = today's table, months <= archive
                                  │
                 attributes.py ──► Delta table attributes (mode, archive, consumer_id, <name>__v<k>)
                                  │
                 api.py (delta-rs, no JVM) ──► /catalog  /consumers/{id}/attributes?archive=  /consumers/{id}/tradelines?archive=
```

- **Catalog:** 13 attributes in catalog version `2024.2`, including revolving utilisation (v1 and v2), 6-month max utilisation, 12-month balance slope, transactor share, payment ratio, instalment paydown, delinquency counts and recency, and worst bucket. Aggregations cover count / sum / max / avg, ratio, monthly-max-ratio, OLS slope and change-ratio.
- **Versioning:** a definition change is a new version (`rev_util__v2`), never an edit, so a model trained on v1 keeps getting v1.
- **Parity:** `reference.py` re-implements every aggregation in pandas without sharing any code with the compiler. The bench compares the two value by value.
- **Data:** `credit-attrs generate` writes a synthetic bureau, because real bureau data cannot be published:
  - 50,000 consumers, 199,538 tradelines, 2019-01 to 2024-12;
  - 8.43M tradeline-month reports;
  - 473,480 reports arriving late;
  - 54,761 second versions (restatements and dispute corrections).

  Consumers have a latent risk and distress episodes in which utilisation climbs and payments fall months before delinquency, so trended attributes carry signal. The outcome is 90+ dpd or charge-off within 12 months of the archive.

## Results

`credit-attrs bench` takes 842 s on a laptop (Spark local[*], Delta 4.0). All numbers come from `reports/bench.json`.

**Parity, compiled Spark SQL vs the pandas reference** (1,927 consumers × 13 attributes, in both point-in-time and latest mode): **0 mismatched values.** Parity was not zero on the first runs. It caught two Spark SQL numeric-semantics traps that would have shipped silently:

- **The `0.95 * balance` literal.** It is DECIMAL (exact) in Spark and binary float in pandas, so the transactor flag flipped for payments at exactly 95% of the balance. The catalog now writes the comparison in integer form: `20 * actual_payment >= 19 * balance`.
- **`AVG` over a DECIMAL `CASE` literal.** Spark rounds the result to the literal's scale. The compiler now casts to DOUBLE before every aggregate.

**Leakage: the share of consumers whose attribute differs between point-in-time and latest data, archive 2022-12:**

| Attribute | Future bads | Goods |
|---|---|---|
| `months_since_dq__v1` | 28.4% | 2.5% |
| `worst_bucket_24m__v1` | 15.5% | 1.4% |
| `dq30_trades_12m__v1` | 11.2% | 1.3% |
| `rev_util_max_6m__v1` | 28.1% | 18.8% |
| `oldest_trade_months__v1` | 0% | 0% |

The difference is concentrated in the people who go on to default: their restated history is the leak. The 2023-06 archive shows the same pattern (32.2% vs 2.9% on `months_since_dq`). Balance-level attributes differ for most consumers at any risk level, because the archive month's own reports arrive the following month.

**Backtest:** a gradient-boosted scorecard, trained on the 2021-06 and 2021-12 archives and tested on later archives. Population is about 43k; bad rate is 15.0–15.2%.

| Test archive | Honest: point-in-time train and test | Leaky backtest: latest train and test | Leaky model in production (point-in-time inputs) |
|---|---|---|---|
| 2022-12 | AUC 0.756, KS 0.390 | AUC **0.783**, KS 0.437 | AUC **0.735**, KS 0.350 |
| 2023-06 | AUC 0.759, KS 0.393 | AUC **0.790**, KS 0.444 | AUC **0.736**, KS 0.351 |

Two costs follow:
- The leaky backtest overstates the model by **0.048–0.054 AUC**. The data is the same; only *which version* of it the attributes saw differs.
- Deployed, the leaky model is **0.021–0.023 AUC worse** than the honest one, because it learned to lean on restated delinquency that never exists at decision time.

Both numbers come from the same code path. Only the `mode` argument to `view()` differs.

**Drift (PSI vs the 2021-06 reference, quarterly archives to 2024-10):**
- 12 of 13 attributes stay below 0.1 (largest: `open_trades` 0.09, `total_balance` 0.017).
- `oldest_trade_months` passes 0.2 in 2022-04 and reaches 1.86 by 2024-10. That is real: the synthetic population is a closed cohort that ages, with no new-to-credit entrants. It is the kind of drift alarm whose cause should be looked up before anyone retrains.

**Definition change `rev_util` v1 → v2** (v2 counts only open cards reported in the last 3 months):
- PSI between the two is 0.023 at 2023-06, which is "no change" by the usual rule of thumb.
- But 1,791 consumers have a v1 value and **no** v2 value: their only cards are charged-off or stale.
- A PSI check alone would have approved swapping the definitions in place. Versioning keeps both columns side by side.

**Cost:**
- Computing one archive (13 attributes, both modes) takes a median of 33.4 s; 23 runs took 731 s.
- `OPTIMIZE ZORDER BY consumer_id` compacts the attribute table from 44 to 23 files, but a Spark point lookup stays at 0.365 s → 0.366 s. At this size the time is Spark job overhead, not I/O.
- The API reads the same table through delta-rs and returns a consumer's attributes in a median of **39 ms** (5 lookups, warm). That is why serving does not use Spark.

## Running it

```bash
uv venv && uv pip install -e ".[dev]"      # Java 17+ needed for Spark
credit-attrs generate                      # data/reports.parquet (~8.4M rows)
credit-attrs load                          # Delta archive, one commit per month
credit-attrs compute 2023-06               # materialise one archive (pit + latest)
credit-attrs sql                           # print the compiled SQL
credit-attrs bench                         # everything above -> reports/bench.json
credit-attrs serve                         # http://localhost:8630/docs
pytest -m "not spark" && pytest -m spark   # catalog tests; Spark/Delta tests (local session)
```

Docker (serving only, no JVM):

```bash
docker build -t credit-attrs .
docker run -p 8630:8630 -v $PWD/data/lake:/data/lake credit-attrs
```

The container reads `CREDIT_ATTRS_LAKE` and `CREDIT_ATTRS_CATALOG`.

Example requests:

```
GET /catalog                                      attributes, versions, descriptions, catalog_version
GET /consumers/1234/attributes?archive=2023-06    point-in-time attributes as of that archive
GET /consumers/1234/tradelines?archive=2023-06    the tradeline-months the bureau held then (Delta version shown)
```

## Layout

```
catalog/attributes.yaml        the catalog: name, version, filter, aggregation (data, reviewed like code)
src/credit_attrs/generate.py   synthetic bureau with late reports, restatements, corrections
src/credit_attrs/lake.py       Delta archive, archive_log, pit/latest views
src/credit_attrs/compiler.py   YAML -> Spark SQL
src/credit_attrs/reference.py  independent pandas implementation (parity)
src/credit_attrs/attributes.py materialise to Delta, partitioned by mode and archive
src/credit_attrs/bench.py      parity, leakage, backtest, drift, cost
src/credit_attrs/api.py        delta-rs serving
docs/adr/                      decisions
```

## Limitations

- **Counts over zero rows are null.** `dq30_trades_12m` is null rather than 0 for a consumer with no qualifying months. Both implementations agree on this. A scorecard needs an explicit default, which belongs in the catalog's next version.
- **Partitioning by archive is a demo choice.** The attribute table is partitioned by `(mode, archive)`. In production, point-in-time attributes would be written once per archive and the latest mode would exist only for investigations like this one.
- **No real-bureau calibration.** The generator's late-report and restatement rates are plausible, not measured. The *size* of the AUC overstatement depends on them; the *sign* does not.
