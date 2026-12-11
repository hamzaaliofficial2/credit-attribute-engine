"""End to end on a small bureau: Delta archive -> compiled attributes -> parity with the reference -> API."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_attrs import api, attributes, compiler, lake, reference
from credit_attrs.generate import generate

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from credit_attrs.spark import session

    root = tmp_path_factory.mktemp("bureau")
    generate(n_consumers=400, seed=3, out=root)
    spark = session(app="credit-attrs-test", cores=2, memory="2g")
    lake.load(spark, root / "reports.parquet", lake=root / "lake", first=60)
    yield spark, root
    spark.stop()


def test_delta_time_travel_is_the_archive(built):
    spark, root = built
    reports = pd.read_parquet(root / "reports.parquet")
    for a in (60, 66):
        got = lake.view(spark, a, "pit", root / "lake").count()
        want = len(reference.view(reports, a, "pit"))
        assert got == want
    assert lake.view(spark, 60, "latest", root / "lake").count() > lake.view(spark, 60, "pit", root / "lake").count()


@pytest.mark.parametrize("mode", ["pit", "latest"])
def test_compiled_sql_matches_reference_implementation(built, mode):
    spark, root = built
    reports = pd.read_parquet(root / "reports.parquet")
    sp = attributes.compute(spark, 64, mode, lake_path=root / "lake").toPandas().set_index("consumer_id").sort_index()
    ref = reference.compute(reference.view(reports, 64, mode)).set_index("consumer_id").reindex(sp.index)
    for c in (a.column for a in compiler.load().attributes):
        assert np.isclose(sp[c].astype(float), ref[c], rtol=1e-9, atol=1e-6, equal_nan=True).all(), c


def test_api_serves_point_in_time_attributes_and_tradelines(built, monkeypatch):
    spark, root = built
    attributes.materialise(spark, [64], ("pit",), out=root / "lake" / "attributes")
    monkeypatch.setattr(api, "LAKE", root / "lake")
    c = TestClient(api.app)
    cid = int(pd.read_parquet(root / "reports.parquet").query("month == 62")["consumer_id"].iloc[0])
    r = c.get(f"/consumers/{cid}/attributes", params={"archive": lake.month_label(64)}).json()
    assert set(r["attributes"]) == {a.column for a in compiler.load().attributes}
    t = c.get(f"/consumers/{cid}/tradelines", params={"archive": lake.month_label(64), "months": 6}).json()
    assert t["tradeline_months"] and max(x["month"] for x in t["tradeline_months"]) <= lake.month_label(64)
    assert c.get(f"/consumers/{cid}/attributes", params={"archive": "1999-01"}).status_code == 422
    assert c.get("/consumers/999999/attributes", params={"archive": lake.month_label(64)}).status_code == 404
    assert len(c.get("/catalog").json()["attributes"]) == 13
