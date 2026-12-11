# 0001: Point-in-time attributes come from Delta time travel, not from date filters

Status: accepted

## Context

**The usual approach and why it fails.** A model is trained on attributes "as of" past dates. The usual implementation filters today's tables with `month <= as_of`, but bureau data is changed after the fact:
- late reports;
- restatements re-sent at charge-off;
- dispute corrections.

A date filter returns the *current* version of past months, which includes facts that arrived later. In the bench that leak makes:
- `months_since_dq` differ for 28% of future defaulters (vs 2.5% of goods);
- the backtest AUC 0.048–0.054 too high;
- the deployed model 0.02 AUC worse than one trained honestly.

**Alternatives considered:**

| Option | Cost |
|---|---|
| Bitemporal columns (`valid_from` / `known_from`) on every table, filtered by `received_month <= as_of` | Works, but every query and every engineer has to remember the second predicate, and one forgotten predicate leaks |
| Snapshot copies per month | 51 copies of an 8.4M-row table |

## Decision

- **One commit per archive month.** `bureau_reports` is append-only and gets exactly one Delta commit per archive month, containing everything received that month.
- **Map business dates to versions.** `archive_log.parquet` maps archive month → Delta version.
- **Read through `view()`.** `view(archive, "pit")` time-travels to that version, then keeps the newest version of each tradeline-month.
- **Latest mode is for measurement only.** It exists only to quantify the leak.
- **Serving uses the same mapping.** The tradelines endpoint uses it through delta-rs and reports the Delta version it read.

## Consequences

- The point-in-time guarantee comes from the storage layer, not from each query remembering a predicate.
- **Retention:**
  - Log retention and `VACUUM` must keep every archive version that a live model was trained on.
  - Compaction (`OPTIMIZE`) on `bureau_reports` adds commits, which is why the archive log stores versions rather than assuming commit k = month k.
  - The attribute table, which is not time-travelled by business date, can be optimised freely.
