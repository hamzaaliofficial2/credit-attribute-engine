# 0002: A versioned YAML catalog, checked against an independent implementation

Status: accepted

## Context

**Attribute definitions change.** For example, revolving utilisation stopped counting charged-off and stale cards. A model trained on the old definition then scores on the new one. The PSI between `rev_util` v1 and v2 is 0.023, small enough to pass a drift check, but 1,791 consumers have a v1 value and no v2 value. An in-place edit would quietly change their scores.

**Hand-written SQL hides numeric-semantics bugs.** Comparing against an independent implementation found two:
- the decimal literal in "payment ≥ 95% of balance";
- `AVG` over a DECIMAL `CASE` literal rounding to its scale.

Neither shows up in a unit test of three rows.

## Decision

- **One catalog file.** Attributes live in `catalog/attributes.yaml`. Each one has a name, version, row filter and one aggregation kind from a small, closed set.
- **Changes are additions.** A change is a new `(name, version)` entry; the column name is `<name>__v<k>`.
- **A compiler generates the SQL.** `compiler.py` turns the catalog into Spark SQL. It casts to DOUBLE before every aggregate and rejects unknown kinds.
- **An independent reference checks it.** `reference.py` implements each aggregation kind in pandas without reading the generated SQL. The bench compares every value for a 1,927-consumer sample in both modes.
  - The current result is 0 mismatches out of about 50k values.
  - Any non-zero result fails the release.

## Consequences

- New aggregation *kinds* cost two implementations. New *attributes* cost one YAML entry.
- Catalog changes are reviewed as data. `credit-attrs sql` prints the exact SQL a change produces.
- Comparisons in the catalog use integer forms (`20 * a >= 19 * b`), so the two engines agree exactly at the boundary.
