import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import inventory as I  # noqa: E402


@pytest.fixture(scope="module")
def r():
    return I.run_all()


def test_policy_by_class_needs_less_stock_for_the_same_fill(r):
    h = r["headline"]
    assert h["stock saving at the same fill (%)"] > 5
    assert h["segmented fill with the same stock (%)"] > h["current fill %"]


def test_every_flow_has_one_site_within_capacity(r):
    for plan in r["plans"].values():
        assert plan.groupby(["region", "channel"]).size().eq(1).all()
        assert (plan.groupby("site")["tonnes_wk"].sum() <= I.ASSUMPTIONS["DC capacity, tonnes per week"] + 1e-6).all()
        assert not ((plan["site"] == "Istanbul e-com cross-dock") & (plan["channel"] != "E-commerce")).any()


def test_free_choice_is_never_worse(r):
    d = r["distribution"]["weekly cost (TL)"].astype(float)
    assert d["D. Optimiser chooses"] <= d.min() * (1 + 1e-6)


def test_expensive_sites_stay_closed(r):
    t, _ = I.distribution_options(r["net"], {"Izmir DC fixed cost, TL per week": 1e8, "e-com cross-dock fixed cost, TL per week": 1e8})
    assert t.loc["D. Optimiser chooses", "sites open"] == "Istanbul DC, Ankara DC"


def test_policies_use_only_history():
    net = I.make_network(seed=1)
    before = I.policies(I.segment(net))["order_up_to_new"]
    net["demand"].loc[net["demand"]["period"] == "future", "cases"] *= 5
    after = I.policies(I.segment(net))["order_up_to_new"]
    assert (before - after).abs().max() < 1e-9


def test_simulation_conserves_demand(r):
    d = r["detail"]["new"]
    assert (d["served"] + d["lost"] - d["demand"]).abs().max() < 1e-6 * d["demand"].max()


def test_higher_target_means_more_stock():
    seg = I.segment(I.make_network(seed=2))
    low, high = (I.policies(seg, {k: f for k in I.FILL_TARGET})["safety_stock"] for f in (.95, .995))
    assert (high >= low).all()


def test_own_data_with_turkish_columns():
    net0 = I.make_network(seed=4)
    d = net0["demand"].assign(Tarih=lambda x: net0["dates"][x["week"]].strftime("%d.%m.%Y"))
    d = d.rename(columns={"sku": "Ürün Kodu", "channel": "Kanal", "cases": "Satış Adedi"})[["Tarih", "Ürün Kodu", "Kanal", "Satış Adedi"]]
    net = I.from_tables(d)
    assert net["columns"]["item"] == "Ürün Kodu" and len(net["sku"]) == 50
    r = I.run_all(net=net, with_distribution=False)
    assert r["distribution"] is None and r["headline"]["unit"].endswith("units")


def test_app_pages():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
    assert not at.exception and not at.error
    at.sidebar.slider[0].set_value(4.0).run()
    assert not at.exception and not at.error
    at.sidebar.radio[0].set_value("Evidence").run()
    assert not at.exception and at.title[0].value == "Does it hold up?"
