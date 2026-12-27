import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import inventory as I  # noqa: E402
import warehouses as W  # noqa: E402

ORDERS = pd.read_csv(HERE / "datasets/supplygraph_orders.csv")


def factory(**k):
    return I.from_tables(ORDERS, test_weeks=10, **k)


@pytest.fixture(scope="module")
def r():
    return I.run_all(factory())


def test_columns_and_weeks_are_recognised(r):
    n = r["net"]
    assert n["columns"]["item"] == "product" and n["columns"]["qty"] == "units"
    assert (n["weeks_history"], n["weeks_future"], len(n["sku"])) == (21, 10, 40)
    assert n["demand"]["cases"].sum() == pytest.approx(ORDERS["units"].sum())


def test_policies_use_only_history():
    net = factory()
    before = I.policies(I.segment(net))["order_up_to_new"]
    net["demand"].loc[net["demand"]["period"] == "future", "cases"] *= 5
    after = I.policies(I.segment(net))["order_up_to_new"]
    assert (before - after).abs().max() < 1e-9


def test_simulation_conserves_demand(r):
    d = r["detail"]["new"]
    assert (d["served"] + d["lost"] - d["demand"]).abs().max() < 1e-6 * d["demand"].max()


def test_higher_target_means_more_stock():
    seg = I.segment(factory())
    low, high = (I.policies(seg, {k: f for k in I.FILL_TARGET})["safety_stock"] for f in (.95, .995))
    assert (high >= low).all()


def test_turkish_file():
    d = ORDERS.assign(Tarih=pd.to_datetime(ORDERS["date"]).dt.strftime("%d.%m.%Y")).rename(columns={"product": "Ürün Kodu", "units": "Satış Adedi"})
    net = I.from_tables(d[["Tarih", "Ürün Kodu", "Satış Adedi"]], test_weeks=10)
    assert net["columns"]["item"] == "Ürün Kodu" and len(net["sku"]) == 40


def test_published_store_results():
    s = {x["year"]: x["headline"]["stock saving at the same fill (%)"] for x in json.loads((HERE / "results/stores.json").read_text()) if x["cover"] == 3}
    assert [round(v) for v in s.values()] == [43, 17, 21]


def test_warehouses():
    share = pd.read_csv(HERE / "results/city_demand.csv", index_col="city")["share"]
    t, plans = W.options(share)
    assert share.sum() == pytest.approx(1, abs=.001) and set(share.index) == set(W.CITIES)
    assert t["average km per unit"].is_monotonic_decreasing
    for p in plans.values():                         # every city uses its nearest warehouse
        sites = p["warehouse"].unique()
        assert all(k == pytest.approx(min(W.km(c, s) for s in sites), abs=1e-6) for c, k in zip(p["city"], p["km"]))


def test_distance():
    assert W.km("Quito", "Guayaquil") == pytest.approx(272, abs=8)


@pytest.mark.parametrize("source", ["Store sales, Ecuador", "Factory orders, Bangladesh", "Upload my data"])
def test_app(source):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value(source).run()
    assert not at.exception and not at.error
