# 0003: Serve attributes with delta-rs; keep Spark for batch

Status: accepted

## Context

Decision systems need one consumer's attributes at request time. The bench measured a Spark point lookup on the attribute table:

| Table state | Files | Median Spark lookup |
|---|---|---|
| Before `OPTIMIZE ZORDER BY consumer_id` | 44 | 0.365 s |
| After | 23 | 0.366 s |

At this size the time is Spark job planning and scheduling, not I/O, so file layout does not help.

## Decision

- **Serving:** the FastAPI service reads the same Delta tables through `deltalake` (delta-rs) and PyArrow dataset filters. It has no JVM and no Spark session.
- **Lookup time:** 39 ms median for a point lookup with mode, archive and consumer filters (5 warm lookups).
- **Batch:** Spark remains the batch engine for compute and backfills; the median is 33 s per archive for 50k consumers × 13 attributes × 2 modes.

## Consequences

- **Small image:** the serving container has no Java.
- **Two readers, one table format:** the Delta protocol features used must be ones delta-rs supports. The bench and the API test both read the same table, which catches a mismatch.
- **Scaling:** at production volumes a key-value store in front of the latest archive would replace scanning Parquet. The Delta table stays the system of record.
