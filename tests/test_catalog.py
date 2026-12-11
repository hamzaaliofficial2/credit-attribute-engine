import numpy as np
import pandas as pd
import pytest

from credit_attrs import compiler, reference
from credit_attrs.bench import ks, psi


def test_catalog_loads_and_compiles_every_attribute():
    cat = compiler.load()
    sql = compiler.compile_sql(cat)
    assert len(cat.attributes) == 13
    for a in cat.attributes:
        assert f"AS {a.column}" in sql
    assert {"rev_util__v1", "rev_util__v2"} <= {a.column for a in cat.attributes}


def test_catalog_rejects_redefinition_without_new_version(tmp_path):
    bad = tmp_path / "c.yaml"
    bad.write_text("""catalog_version: x
attributes:
  - {name: a, version: 1, description: d, where: "true", agg: max, expr: bucket}
  - {name: a, version: 1, description: changed, where: "true", agg: min, expr: bucket}
""")
    with pytest.raises(ValueError, match="new version"):
        compiler.load(bad)
    bad.write_text("""catalog_version: x
attributes:
  - {name: a, version: 1, description: d, where: "true", agg: median, expr: bucket}
""")
    with pytest.raises(ValueError, match="unknown agg"):
        compiler.load(bad)


def _reports():
    # one consumer, one card; month 10 is reported late (received 12) and month 9 is restated later
    rows = []
    for m in range(0, 11):
        rows.append(dict(tradeline_id=1, consumer_id=7, product="card", month=m, open_month=0, credit_limit=1000.0,
                         original_amount=1000.0, balance=100.0 * (m + 1) / 2, scheduled_payment=25.0,
                         actual_payment=25.0, bucket=0, status="open", version=1, received_month=m + (2 if m == 10 else 1)))
    rows[9]["actual_payment"] = 475.0                                          # 95% of the 500 balance: a transactor month
    rows.append({**rows[9], "bucket": 2, "version": 2, "received_month": 14})
    return pd.DataFrame(rows)


def test_point_in_time_view_excludes_late_and_restated_reports():
    r = _reports()
    pit = reference.view(r, 10, "pit")
    latest = reference.view(r, 10, "latest")
    assert pit["month"].max() == 9 and latest["month"].max() == 10          # month 10 arrived at month 12
    assert pit.loc[pit["month"] == 9, "bucket"].item() == 0                   # restatement sent at month 14
    assert latest.loc[latest["month"] == 9, "bucket"].item() == 2
    a_pit = reference.compute(pit).iloc[0]
    a_lat = reference.compute(latest).iloc[0]
    assert a_pit["worst_bucket_24m__v1"] == 0 and a_lat["worst_bucket_24m__v1"] == 2
    assert a_pit["months_since_dq__v1"] == 99 and a_lat["months_since_dq__v1"] == 1
    assert a_pit["rev_util__v1"] == pytest.approx(0.5)                        # month 9 balance 500 / 1000
    assert a_pit["rev_bal_slope_12m__v1"] == pytest.approx(50.0)              # +50 per month
    assert a_pit["transactor_share_12m__v1"] == pytest.approx(1 / 10)         # exactly at the 95% boundary counts


def test_psi_and_ks():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, pd.Series(rng.normal(0, 1, 5000))) < 0.01
    assert psi(a, pd.Series(rng.normal(1, 1, 5000))) > 0.25
    y = np.r_[np.zeros(500), np.ones(500)]
    assert ks(y, np.r_[np.zeros(500), np.ones(500)]) == pytest.approx(1.0)
