"""Inventory and Distribution Optimizer. Run:  streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import inventory as I
import warehouses as W
from tables import read_upload
from ui import AMBER, GREY, INK, kpi, nice_layout, setup

HERE = Path(__file__).parent
setup("Inventory and Distribution Optimizer")
YEARS = {"2016-08-28": "September 2015 to August 2016", "2017-02-26": "March 2016 to February 2017", "2017-08-15": "August 2016 to August 2017"}


@st.cache_data
def stores():
    return json.loads((HERE / "results/stores.json").read_text())


@st.cache_data
def places():
    s = pd.read_csv(HERE / "results/city_demand.csv", index_col="city")["share"]
    return s, *W.options(s)


@st.cache_data(show_spinner="Simulating…", max_entries=20)
def run(dem, items, cover, targets, weeks):
    return I.run_all(I.from_tables(dem, items, test_weeks=weeks, current_cover=cover), fill_target=dict(targets))


def num(v):
    return np.nan if v is None else float(v)


def show(h, fr, classes, points, cover, unit_name):
    save, same = num(h["stock saving at the same fill (%)"]), num(h["segmented fill with the same stock (%)"])
    c = st.columns(3)
    kpi(c[0], "Stock for the same fill rate", "n/a" if np.isnan(save) else f"{-save:+.0f}%", "no equal fill rate in the tested range" if np.isnan(save) else
        f"{num(h['current stock (m)']):.1f} to {num(h['segmented stock for the same fill (m)']):.1f} {h['unit']}", save > 0)
    kpi(c[1], "Fill rate of the simple rule", f"{num(h['current fill %']):.2f}%", f"{cover:g} weeks of stock for every item")
    kpi(c[2], unit_name, f"{points}", "each with its own policy")
    fig = go.Figure()
    f = pd.DataFrame(fr)
    for pol, col in (("Same weeks for all", GREY), ("Policy by class", AMBER)):
        g = f[f["policy"] == pol].sort_values("stock value (m)")
        fig.add_scatter(x=g["stock value (m)"], y=g["fill %"], mode="lines+markers", name=pol, line=dict(color=col, width=2.6), marker=dict(size=8), text=g["setting"],
                        hovertemplate="%{text}<br>stock %{x:.2f}<br>fill %{y:.2f}%<extra></extra>")
    fig.add_scatter(x=[num(h["current stock (m)"])], y=[num(h["current fill %"])], mode="markers+text", text=["Simple rule"], textposition="bottom right", marker=dict(size=15, color=INK), showlegend=False)
    fig = nice_layout(fig, "Each point is one simulation of the test weeks. Up and to the left is better.", 440)
    fig.update_layout(xaxis=dict(title=f"average stock ({h['unit']})", tickformat=None), yaxis=dict(title="fill rate", ticksuffix="%", tickformat=".2f" if f["fill %"].min() > 99 else ".1f"), hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Policy by class**")
    t = pd.DataFrame(classes)
    t["target_service"] = 100 * t["target_service"]
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "class": "Class", "skus": "Items", "target_service": st.column_config.NumberColumn("Fill target, %", format="%.1f"), "avg_cv": "Variability (CV)", "safety_weeks": "Safety stock, weeks",
        "new_cover_weeks": "New order-up-to, weeks", "current_cover_weeks": "Simple rule, weeks", "fill % current": "Fill, simple rule, %", "fill % segmented": "Fill, new, %", "stock value change %": "Stock change, %"})


st.sidebar.title("Inventory and Distribution Optimizer")
src = st.sidebar.radio("Data", ["Store sales, Ecuador", "Factory orders, Bangladesh", "Upload my data"])
st.title("Inventory and Distribution Optimizer")

if src == "Store sales, Ecuador":
    R = stores()
    year = st.sidebar.selectbox("Test year", list(YEARS), index=2, format_func=YEARS.get)
    cover = st.sidebar.select_slider("Simple rule: weeks of stock for every item", [2.0, 2.5, 3.0, 3.5, 4.0], 3.0)
    r = next(x for x in R if x["year"] == year and x["cover"] == cover)
    st.markdown('<span class="hint">Real weekly sales of 8 consumer goods families in 54 stores. The policy is set on earlier weeks and tested on 52 weeks it has never seen.</span>', unsafe_allow_html=True)
    a, b, c, d = st.tabs(["Stock", "Warehouses", "How sure is it?", "Method and limits"])
    with a:
        show(r["headline"], r["frontier"], r["classes"], r["points"], cover, "Stock points")
    with b:
        s, t, plans = places()
        n = st.select_slider("Number of warehouses", [1, 2, 3, 4, 5], 2)
        x, p = t.iloc[n - 1], plans[n]
        k = st.columns(3)
        kpi(k[0], "Best cities", x["cities"], "out of 22 cities with a store")
        kpi(k[1], "Average distance to the store", f"{x['average km per unit']:.0f} km", "per unit sold, straight line")
        kpi(k[2], "Less distance than one warehouse", f"{x['less distance than one, %']:.0f}%", "", True)
        fig = go.Figure()
        for h_, g in p.groupby("warehouse"):
            xs, ys = [], []
            for q in g["city"]:
                xs += [W.CITIES[h_][1], W.CITIES[q][1], None]; ys += [W.CITIES[h_][0], W.CITIES[q][0], None]
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#bdbdbd", width=1.5), hoverinfo="skip", showlegend=False)
        big = p["share"] > .017
        fig.add_scatter(x=[W.CITIES[q][1] for q in p["city"]], y=[W.CITIES[q][0] for q in p["city"]], mode="markers+text", text=[q if m or q == w else "" for q, m, w in zip(p["city"], big, p["warehouse"])],
                        textposition=["middle left" if q in ("Santo Domingo", "Latacunga", "Ambato") else "middle right" for q in p["city"]], marker=dict(size=9 + 60 * p["share"] ** .7, color=[AMBER if q == w else INK for q, w in zip(p["city"], p["warehouse"])]), customdata=np.c_[p["city"], 100 * p["share"], p["km"]],
                        hovertemplate="%{customdata[0]}<br>%{customdata[1]:.1f}% of demand<br>%{customdata[2]:.0f} km<extra></extra>", showlegend=False)
        fig = nice_layout(fig, "Amber: warehouse. Circle size: share of demand.", 560)
        fig.update_layout(hovermode="closest", xaxis=dict(visible=False, range=[-82.2, -76.6]), yaxis=dict(visible=False, range=[-4.4, 1.4], scaleanchor="x", scaleratio=1))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption("Exact answer: every combination of cities is tried. The model counts distance only. Building and running cost would limit the number of warehouses.")
    with c:
        g = pd.DataFrame([{"Test year": YEARS[x["year"]], "weeks": f"{x['cover']:g} weeks", "s": x["headline"]["stock saving at the same fill (%)"]} for x in R])
        st.markdown("Stock saved at the same fill rate, for each test year and each simple rule it is compared with. A minus means that the policy needed more stock. An empty cell means the two policies had no fill rate in common.")
        st.dataframe(g.pivot(index="Test year", columns="weeks", values="s").loc[list(YEARS.values())].reset_index(), hide_index=True, width="stretch",
                     column_config={f"{w:g} weeks": st.column_config.NumberColumn(format="%.0f%%") for w in (2, 2.5, 3, 3.5, 4)})
        st.markdown("The saving depends on the year. The policy by class needed less stock in the first two test years and more in the last one, which was calm. "
                    "On 31 weeks of orders from a real factory (see the second data source) it needed about 3% more.")
        v = json.loads((HERE / "results/forecast_value.json").read_text())["cases"]["reliable"]["98.0%"]["weeks of stock"]
        st.markdown("**What did work: a stock level that follows a good forecast.** Average weeks of stock needed to serve 98% of demand, August 2016 to August 2017, lead time two weeks. The forecasts come from "
                    "[Demand Forecasting Studio](https://github.com/berkanhosgul/demand-forecasting-studio).")
        st.dataframe(pd.DataFrame({"Stock level set by": [k[0].upper() + k[1:] for k in v], "Weeks of stock": list(v.values())}).sort_values("Weeks of stock"), hide_index=True, width="stretch")
    with d:
        st.markdown("""
1. Items are grouped by volume (ABC) and by how much their demand varies (XYZ).
2. Each group gets a fill-rate target. Safety stock covers uncertain demand and uncertain lead times: `k · √((L+R)·σ²demand + demand²·σ²lead time)`.
3. Both rules face the same weeks: weekly orders, random lead times, lost sales.
4. The warehouse model tries every combination of cities and keeps the one with the shortest average distance.

**Limits.** The data has no stock levels, prices or lead times. The simple rule is an assumption, not the retailer’s real rule. Lead time is assumed to be about one week. Stock is counted in units.""")
    st.caption("Data: Kaggle, Store Sales - Time Series Forecasting (Corporación Favorita). The raw data is not included; evidence/build_results.py rebuilds the results from your own download.")
else:
    cover = st.sidebar.slider("Simple rule: weeks of stock for every item", 1.5, 6.0, 3.0, 0.5)
    with st.sidebar.expander("Fill-rate targets"):
        level = {"A": st.slider("A items (80% of volume)", 90.0, 99.8, 99.0, 0.1), "B": st.slider("B items (next 15%)", 85.0, 99.8, 98.0, 0.1), "C": st.slider("C items (last 5%)", 80.0, 99.8, 96.0, 0.1)}
    targets = {k: float(np.clip(1 - (1 - level[k[0]] / 100) * (1 - v) / (1 - I.FILL_TARGET[k[0] + "Y"]), .5, .999)) for k, v in I.FILL_TARGET.items()}
    items = None
    if src == "Factory orders, Bangladesh":
        dem, weeks = pd.read_csv(HERE / "datasets/supplygraph_orders.csv"), 10
        st.markdown('<span class="hint">Real daily orders from distributors to a large consumer goods company, 40 products, January to August 2023. Policy set on 21 weeks, tested on the last 10.</span>', unsafe_allow_html=True)
    else:
        up = st.sidebar.file_uploader("Demand history (item, date, quantity; optional warehouse, channel)", type=["csv", "xlsx"])
        ui = st.sidebar.file_uploader("Optional: item list (cost, weight, lead time, shelf life)", type=["csv", "xlsx"])
        a, b = st.sidebar.columns(2)
        a.download_button("Demand template", (HERE / "templates/demand.csv").read_bytes(), "demand.csv")
        b.download_button("Item template", (HERE / "templates/items.csv").read_bytes(), "items.csv")
        if up is None:
            st.info("Upload a demand file on the left. One row per item and week is enough. Turkish or English column names both work.")
            st.stop()
        dem, items, weeks = read_upload(up), read_upload(ui) if ui else None, 52
    try:
        r = run(dem, items, cover, tuple(targets.items()), weeks)
    except Exception as e:
        st.error(f"This file could not be used: {e}")
        st.stop()
    show(r["headline"], r["frontier"], r["policy_table"].join(r["by_class"]).reset_index(), len(r["policy"]), cover, "Items")
    p = r["policy"][["class", "mean_wk", "cv", "safety_stock", "order_up_to_new", "order_up_to_current"]].round(2)
    st.download_button("Download the policy (CSV)", p.to_csv().encode("utf-8-sig"), "policy.csv")
    if src == "Factory orders, Bangladesh":
        st.markdown("This short file is a useful warning. At 3 weeks of stock the simple rule already serves almost every order, so there is little to improve, and the policy by class needs about 3% more stock for the same fill rate.")
        st.caption("Data: SupplyGraph, A. T. Wasi, M. S. Islam, A. R. Akib, 2024, arXiv:2401.15299 (GNU LGPL 2.1).")
