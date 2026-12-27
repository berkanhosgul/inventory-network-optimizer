"""Inventory and Distribution Optimizer. Run:  streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import inventory as I
from tables import read_upload
from ui import AMBER, GREY, INK, PALE, kpi, nice_layout, setup

HERE = Path(__file__).parent
setup("Inventory and Distribution Optimizer")


@st.cache_data(show_spinner="Simulating 52 weeks for every policy…", max_entries=30)
def study(seed, cover, targets, izmir, dock):
    return I.run_all(seed=seed, cover=cover, fill_target=dict(targets),
                     assumptions={"Izmir DC fixed cost, TL per week": izmir * 1000, "e-com cross-dock fixed cost, TL per week": dock * 1000})


def pct(v, d=0):
    return "n/a" if v is None or np.isnan(v) else f"{v:.{d}f}%"


# --------------------------------------------------------------------------- inputs
st.sidebar.title("Inventory and Distribution Optimizer")
page = st.sidebar.radio("Page", ["Optimizer", "Evidence"])

if page == "Evidence":
    st.title("Does it hold up?")
    t = pd.read_csv(HERE / "evidence/robustness.csv")
    ok = t["stock_saving_same_fill"].dropna()
    st.subheader("40 different synthetic networks")
    c = st.columns(3)
    kpi(c[0], "Less stock, same fill rate", f"{ok.median():.0f}%", f"median; 8 of 10 networks between {ok.quantile(.1):.0f}% and {ok.quantile(.9):.0f}%", True)
    kpi(c[1], "Networks where it saves stock", f"{(ok > 0).sum()} of {len(ok)}", "one more could not be compared at equal fill")
    kpi(c[2], "Lower distribution cost", f"{t['network_saving'].median():.1f}%", f"median; range {t['network_saving'].min():.1f}% to {t['network_saving'].max():.1f}%")
    g = ok.sort_values()
    fig = go.Figure(go.Bar(x=list(range(1, len(g) + 1)), y=g, marker_color=AMBER))
    fig = nice_layout(fig, "Stock saved at the same fill rate, one bar per network", 340)
    fig.update_layout(xaxis_title="networks, smallest to largest saving", yaxis=dict(ticksuffix="%", title=""), hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Real sales data")
    st.markdown("Same policy on real weekly sales of 8 consumer goods families in 54 stores (Corporación Favorita, Ecuador). "
                "Policies are set on earlier weeks only, then tested on 52 unseen weeks.")
    st.dataframe(pd.DataFrame(json.loads((HERE / "evidence/real_data_results.json").read_text())), hide_index=True, width="stretch",
                 column_config={"fill rate %": st.column_config.NumberColumn(format="%.1f"), "less stock at the same fill %": st.column_config.NumberColumn(format="%.1f")})
    st.caption("The comparison rule, three weeks of stock for every item, is an assumption about today's practice, not the retailer's real rule. "
               "Source: Kaggle, Store Sales - Time Series Forecasting.")
    st.stop()

src = st.sidebar.radio("Data", ["Synthetic Turkish network", "Upload my data"])
cover = st.sidebar.slider("Today's rule: weeks of stock for every item", 1.5, 6.0, 3.0, 0.5)
with st.sidebar.expander("Fill-rate targets", expanded=False):
    tA = st.slider("A items (80% of value)", 90.0, 99.8, 99.0, 0.1)
    tB = st.slider("B items (next 15%)", 85.0, 99.8, 98.0, 0.1)
    tC = st.slider("C items (last 5%)", 80.0, 99.8, 96.0, 0.1)
targets = {}
for k, v in I.FILL_TARGET.items():        # keep the X/Y/Z spread of the default targets around each A/B/C level
    base = I.FILL_TARGET[k[0] + "Y"]
    level = {"A": tA, "B": tB, "C": tC}[k[0]] / 100
    targets[k] = float(np.clip(1 - (1 - level) * (1 - v) / (1 - base), .5, .999))

if src == "Synthetic Turkish network":
    seed = st.sidebar.number_input("Network number (each one has different products and demand)", 1, 999, 7)
    with st.sidebar.expander("Site costs"):
        izmir = st.slider("Izmir distribution centre, TL thousand a week", 0, 500, 180, 10)
        dock = st.slider("E-commerce cross-dock, TL thousand a week", 0, 500, 60, 10)
    r = study(int(seed), cover, tuple(targets.items()), izmir, dock)
else:
    dem = st.sidebar.file_uploader("Demand history (item, date, quantity; optional warehouse, channel)", type=["csv", "xlsx"])
    items = st.sidebar.file_uploader("Optional: item list (cost, weight, lead time, shelf life)", type=["csv", "xlsx"])
    a, b = st.sidebar.columns(2)
    a.download_button("Demand template", (HERE / "templates/demand.csv").read_bytes(), "demand.csv")
    b.download_button("Item template", (HERE / "templates/items.csv").read_bytes(), "items.csv")
    if dem is None:
        st.title("Inventory and Distribution Optimizer")
        st.info("Upload a demand file on the left. One row per item and week is enough; Turkish or English column names both work.")
        st.stop()
    try:
        with st.spinner("Setting policies and simulating…"):
            net = I.from_tables(read_upload(dem), read_upload(items) if items else None, current_cover=cover)
            r = I.run_all(net=net, cover=cover, with_distribution=False, fill_target=targets)
    except Exception as e:
        st.error(f"This file could not be used: {e}")
        st.stop()

# --------------------------------------------------------------------------- results
h, d = r["headline"], r["distribution"]
st.title("Inventory and Distribution Optimizer")
st.markdown('<span class="hint">' + (
    "How much stock does each product need, and which sites should serve which region? Synthetic data: a factory in Kocaeli, "
    "2 distribution centres, 15 cities, 3 channels, 50 products." if d is not None else
    f"Your data: {len(r['net']['sku'])} stock points. Policies are set on the earlier weeks and tested on the last {r['net']['weeks_future']}.")
    + "</span>", unsafe_allow_html=True)
save, same = h["stock saving at the same fill (%)"], h["segmented fill with the same stock (%)"]
c = st.columns(4)
kpi(c[0], "Less stock, same fill rate", pct(save), "no equal-fill point in the tested range" if np.isnan(save) else
    f"{h['current stock (m)']:.0f} to {h['segmented stock for the same fill (m)']:.0f} {h['unit']}", save > 0)
kpi(c[1], "Fill rate, same stock", pct(same, 1), f"today {h['current fill %']:.1f}%", same > h["current fill %"])
if d is not None:
    best = d["weekly cost (TL)"].astype(float).idxmin()
    kpi(c[2], "Lower distribution cost", f"{d.loc[best, 'saving vs today (%)']:.1f}%", best.split(". ")[1] if not best.startswith("D") else d.loc[best, "sites open"],
        d.loc[best, "saving vs today (%)"] > 0)
kpi(c[3], "Product classes", r["policy"]["class"].nunique(), "value (ABC) by variability (XYZ)")

tabs = st.tabs(["Stock against service", "Policy by class", "Distribution network", "Method and assumptions"])
with tabs[0]:
    fr = r["frontier"]
    fig = go.Figure()
    for pol, name, col in [("One size for all SKUs", "Same weeks of stock for all", GREY), ("Segmented (ABC/XYZ)", "Policy by class", AMBER)]:
        g = fr[fr["policy"] == pol].sort_values("stock value (m)")
        fig.add_scatter(x=g["stock value (m)"], y=g["fill %"], mode="lines+markers", name=name, line=dict(color=col, width=2.6), marker=dict(size=8),
                        text=g["setting"], hovertemplate="%{text}<br>stock %{x:.1f}<br>fill %{y:.2f}%<extra></extra>")
    fig.add_scatter(x=[h["current stock (m)"]], y=[h["current fill %"]], mode="markers+text", name="Today", text=["Today"], textposition="bottom right",
                    marker=dict(size=15, color=INK), showlegend=False)
    fig = nice_layout(fig, "Each point is a 52-week simulation. Up and to the left is better.", 450)
    fig.update_layout(xaxis_title=f"average stock ({h['unit']})", yaxis=dict(title="fill rate", ticksuffix="%", tickformat=".1f"), hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    st.markdown("**With the fill-rate targets you set**")
    st.dataframe(r["comparison"], width="stretch")
with tabs[1]:
    st.dataframe(r["policy_table"].join(r["by_class"]).assign(target_service=lambda x: 100 * x["target_service"]), width="stretch", column_config={
        "skus": "Items", "target_service": st.column_config.NumberColumn("Fill target, %", format="%.1f"), "avg_cv": "Variability (CV)",
        "safety_weeks": "Safety stock, weeks", "new_cover_weeks": "New order-up-to, weeks", "current_cover_weeks": "Today, weeks",
        "fill % current": "Fill today, %", "fill % segmented": "Fill new, %", "stock value change %": "Stock change, %"})
    p = r["policy"][["category", "class", "mean_wk", "cv", "target_service", "safety_stock", "order_up_to_new", "order_up_to_current"]].round(2)
    st.markdown("**Order-up-to level for every item**")
    st.dataframe(p, width="stretch")
    st.download_button("Download the policy (CSV)", p.to_csv().encode("utf-8-sig"), "policy.csv")
with tabs[2]:
    if d is None:
        st.info("The site model needs regions and freight rates, so it runs on the synthetic network only.")
    else:
        cost = d["weekly cost (TL)"].astype(float) / 1e6
        names = ["2 centres (today)", "+ e-commerce cross-dock", "+ Izmir centre", "Optimiser chooses freely"]
        fig = go.Figure(go.Bar(x=cost, y=names, orientation="h", marker_color=[AMBER if v == cost.min() else PALE for v in cost],
                               text=[f"{v:.2f}  ({s:.1f}% less)" if s else f"{v:.2f}" for v, s in zip(cost, d["saving vs today (%)"])], textposition="outside"))
        fig = nice_layout(fig, "Transport, handling and site cost, TL million a week", 300)
        fig.update_layout(yaxis=dict(autorange="reversed", tickformat=None), xaxis_title="", hovermode="closest")
        st.plotly_chart(fig, width="stretch")
        opt = st.selectbox("Who serves whom", list(r["plans"]), index=3, format_func=lambda k: names["ABCD".index(k[0])])
        pl = r["plans"][opt]
        fig = go.Figure()
        site_xy = {**{k: I.CITIES[v] for k, v in {**I.DCS, **I.OPTIONAL_SITES}.items()}}
        colr = {"Istanbul DC": INK, "Ankara DC": AMBER, "Izmir DC": "#777777", "Istanbul e-com cross-dock": "#c9a063"}
        ch = st.radio("Channel", list(I.CHANNELS), horizontal=True)
        for s, g in pl[pl["channel"] == ch].groupby("site"):
            xs, ys = [], []
            for reg in g["region"]:
                xs += [site_xy[s][1], I.CITIES[reg][1], None]; ys += [site_xy[s][0], I.CITIES[reg][0], None]
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=colr[s], width=1.6), name=s, hoverinfo="skip")
            fig.add_scatter(x=[I.CITIES[c_][1] for c_ in g["region"]], y=[I.CITIES[c_][0] for c_ in g["region"]], mode="markers+text", text=g["region"],
                            textposition="top center", marker=dict(size=8 + g["tonnes_wk"] ** .5, color=colr[s]), showlegend=False,
                            customdata=g[["tonnes_wk", "km"]], hovertemplate="%{text}<br>%{customdata[0]:.0f} tonnes a week<br>%{customdata[1]:.0f} km<extra></extra>")
        fig = nice_layout(fig, "", 460)
        fig.update_layout(hovermode="closest", xaxis=dict(visible=False, range=[25.5, 43]), yaxis=dict(visible=False, range=[35.8, 42.2], scaleanchor="x", scaleratio=1.28))
        st.plotly_chart(fig, width="stretch")
        st.caption("Circle size is weekly volume. Mixed-integer programme solved with HiGHS: every region and channel gets one site, within capacity.")
with tabs[3]:
    st.markdown("""
1. Items are grouped by value (ABC) and by how much their demand varies (XYZ).
2. Each group gets a fill-rate target. The safety stock that meets it covers demand and lead-time uncertainty: `k · √((L+R)·σ²demand + demand²·σ²lead time)`.
3. Both rules run through the same 52 unseen weeks: weekly orders, random lead times, lost sales, expiry.
4. A mixed-integer programme assigns each region and channel to a site.

Costs, distances and demand are assumptions, so read the results as a comparison of rules, not as a forecast of savings for a real company.""")
    st.dataframe(pd.Series(I.ASSUMPTIONS, name="value").to_frame(), width="stretch")
