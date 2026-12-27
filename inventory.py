"""
inventory.py: inventory and distribution optimisation (traditional trade, retail, e-commerce)
================================================================================================================
An illustrative Turkish FMCG network (synthetic, no company data):
  1 factory (Kocaeli) -> 2 distribution centres (Istanbul, Ankara) -> 15 regions x 3 channels
  50 SKUs in home care, personal care and foods; weekly demand with seasonality, promotions and an e-commerce trend.

What it does
  1. ABC/XYZ segmentation of SKUs (value x demand variability)
  2. A stock policy per segment: service target -> safety stock -> order-up-to level
         SS = z * sqrt((L + R) * sigma_D^2 + D^2 * sigma_L^2)
  3. A 52-week simulation of the current one-size policy vs. the segmented policy (fill rate, stock, waste)
  4. A distribution model (mixed-integer programme, SciPy/HiGHS): which DC serves which region and channel,
     and whether an Izmir DC or an Istanbul e-commerce cross-dock pays off.

All cost and network figures are assumptions for illustration and are listed in ASSUMPTIONS.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from tables import dayfirst, norm, to_number

# --------------------------------------------------------------------------- assumptions
CITIES = {  # name: (lat, lon, approx. population in millions) - population used only as a demand weight
    "Istanbul": (41.01, 28.98, 15.7), "Ankara": (39.93, 32.86, 5.8), "Izmir": (38.42, 27.14, 4.5),
    "Bursa": (40.19, 29.06, 3.2), "Antalya": (36.90, 30.71, 2.7), "Konya": (37.87, 32.48, 2.3),
    "Adana": (37.00, 35.32, 2.3), "Gaziantep": (37.07, 37.38, 2.2), "Kocaeli": (40.77, 29.92, 2.1),
    "Mersin": (36.80, 34.63, 1.9), "Diyarbakir": (37.91, 40.24, 1.8), "Kayseri": (38.73, 35.49, 1.4),
    "Samsun": (41.29, 36.33, 1.4), "Trabzon": (41.00, 39.72, 0.8), "Erzurum": (39.90, 41.27, 0.75),
}
FACTORY = "Kocaeli"
DCS = {"Istanbul DC": "Istanbul", "Ankara DC": "Ankara"}
OPTIONAL_SITES = {"Izmir DC": "Izmir", "Istanbul e-com cross-dock": "Istanbul"}
CHANNELS = {  # share of volume, demand noise (CV), weekly growth, order size note
    "Traditional trade": dict(share=0.45, cv=0.35, growth=0.000),
    "Modern retail": dict(share=0.40, cv=0.25, growth=0.000),
    "E-commerce": dict(share=0.15, cv=0.45, growth=0.004),
}
ASSUMPTIONS = {
    "road distance = straight line x": 1.25,
    "trunk truck (factory->DC), TL per tonne-km": 2.2,
    "delivery to traditional trade / retail, TL per tonne-km": 3.6,
    "e-commerce delivery, TL per tonne-km (small drops)": 7.5,
    "e-commerce delivery via cross-dock, TL per tonne-km": 5.0,
    "DC handling, TL per tonne": 450,
    "cross-dock handling, TL per tonne": 300,
    "Izmir DC fixed cost, TL per week": 180_000,
    "e-com cross-dock fixed cost, TL per week": 60_000,
    "DC capacity, tonnes per week": 1_600,
    "inventory holding cost, % of value per year": 25,
    "review period, weeks": 1,
}
FILL_TARGET = {  # segmented targets: share of demand served from stock (case fill rate)
    "AX": 0.995, "AY": 0.99, "AZ": 0.985, "BX": 0.985, "BY": 0.98, "BZ": 0.975, "CX": 0.965, "CY": 0.96, "CZ": 0.95,
}
CURRENT_COVER_WEEKS = 3.0  # current rule: order up to 3 weeks of average demand for every SKU


def km(a, b):
    (la1, lo1, _), (la2, lo2, _) = CITIES[a], CITIES[b]
    p1, p2, dl = math.radians(la1), math.radians(la2), math.radians(lo2 - lo1)
    d = math.acos(min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl))) * 6371
    return d * ASSUMPTIONS["road distance = straight line x"]


# --------------------------------------------------------------------------- 1. network and demand
def make_network(weeks_history=156, weeks_future=52, seed=7):
    rng = np.random.default_rng(seed)
    cats = (["Home care"] * 18) + (["Personal care"] * 17) + (["Foods"] * 15)
    sku = pd.DataFrame({"sku": [f"SKU{i + 1:02d}" for i in range(50)], "category": cats})
    pop = rng.pareto(1.3, 50) + 0.15                                # a few big SKUs, a long tail
    sku["base_cases_wk"] = (pop / pop.sum() * 250_000).round(1)      # national cases per week
    sku["case_value_tl"] = np.where(sku["category"] == "Foods", rng.uniform(180, 420, 50), rng.uniform(260, 900, 50)).round(0)
    sku["case_kg"] = np.where(sku["category"] == "Foods", rng.uniform(6, 12, 50), rng.uniform(4, 9, 50)).round(1)
    sku["shelf_life_wk"] = np.where(sku["category"] == "Foods", rng.integers(16, 40, 50), 104)
    sku["noise_mult"] = rng.uniform(0.6, 1.8, 50) * np.where(sku["base_cases_wk"] < sku["base_cases_wk"].median(), 1.4, 1.0)
    sku["promo_lift"] = rng.uniform(0.2, 0.8, 50)
    sku["lt_mean_wk"] = rng.choice([1, 1, 1, 2], 50)               # factory production + transport lead time
    sku["lt_sd_wk"] = np.where(sku["lt_mean_wk"] == 2, 0.5, 0.3)

    regions = pd.DataFrame([(c, v[2]) for c, v in CITIES.items()], columns=["region", "pop"])
    regions["share"] = regions["pop"] / regions["pop"].sum()

    T = weeks_history + weeks_future
    t = np.arange(T)
    rows = []
    for _, s in sku.iterrows():
        season = 1 + (0.25 if s["category"] == "Personal care" else 0.12) * np.sin(2 * np.pi * (t - 18) / 52)
        promo = (rng.random(T) < 0.08) * s["promo_lift"]
        for ch, c in CHANNELS.items():
            trend = (1 + c["growth"]) ** t
            mean = s["base_cases_wk"] * c["share"] * season * trend * (1 + promo)
            cv = c["cv"] * s["noise_mult"]
            shape = 1 / cv ** 2
            d = rng.gamma(shape, mean / shape)
            rows.append(pd.DataFrame({"sku": s["sku"], "channel": ch, "week": t, "cases": d}))
    dem = pd.concat(rows, ignore_index=True)
    dem["period"] = np.where(dem["week"] < weeks_history, "history", "future")
    return {"sku": sku, "regions": regions, "demand": dem, "weeks_history": weeks_history, "weeks_future": weeks_future,
            "dates": pd.date_range("2022-01-03", periods=T, freq="W-MON")}


# --------------------------------------------------------------------------- 1b. your own data
ITEM_GUESS = {
    "item": r"^(sku|item|item_id|product|product_code|urun|urun_kodu|material|malzeme|family)$",
    "location": r"^(store|store_nbr|location|region|bolge|warehouse|depo|dc|site|customer|musteri|city|sehir)$",
    "channel": r"^(channel|kanal|segment|trade_channel)$",
    "date": r"^(date|tarih|week|hafta|week_start|period|donem|ds)$",
    "qty": r"^(qty|quantity|sales|demand|units|cases|koli|adet|satis|satis_adedi|miktar|order_qty|shipments)$",
    "value": r"^(value|unit_value|unit_cost|cost|price|case_value|birim_fiyat|fiyat|maliyet|birim_maliyet)$",
    "weight": r"^(weight|kg|case_kg|unit_kg|agirlik)$",
    "lead_time": r"^(lead_time|lead_time_wk|lt|tedarik_suresi|teslim_suresi)$",
    "lead_time_sd": r"^(lead_time_sd|lt_sd|lead_time_std)$",
    "shelf_life": r"^(shelf_life|shelf_life_wk|raf_omru)$",
    "category": r"^(category|kategori|brand|marka|group|grup)$",
}


def _guess(cols, role, taken=()):
    import re
    pat = re.compile(ITEM_GUESS[role])
    for c in cols:
        if c not in taken and pat.match(norm(c)):
            return c
    words = ITEM_GUESS[role].strip("^$()").split("|")
    for c in cols:
        n = norm(c)
        if c not in taken and any(w in n.split("_") for w in words):
            return c
    return None


def from_tables(demand, items=None, columns=None, test_weeks=52, current_cover=3.0, lead_time_wk=1.0, lead_time_sd=0.3):
    """Build the model from your own data.
    demand: one row per item (x location / channel) x date with a quantity - daily or weekly, any column names.
    items (optional): item master with value per unit, weight, lead time, lead-time spread, shelf life, category.
    The last `test_weeks` weeks are simulated; policies are set on the weeks before them only."""
    cols = dict(columns or {})
    d = demand.copy()
    d.columns = [str(c).strip() for c in d.columns]
    taken = set(cols.values())
    for role in ("date", "item", "location", "channel", "qty"):
        if role not in cols:
            g = _guess(d.columns, role, taken)
            if g:
                cols[role] = g
                taken.add(g)
    missing = [r for r in ("date", "item", "qty") if r not in cols]
    if missing:
        raise ValueError(f"Could not find column(s) for {missing} in {list(d.columns)}")
    date = pd.to_datetime(d[cols["date"]], errors="coerce", dayfirst=dayfirst(d[cols["date"]]))
    qty = to_number(d[cols["qty"]]).clip(lower=0)
    item = d[cols["item"]].astype(str).str.strip()
    key = item + (" | " + d[cols["location"]].astype(str).str.strip() if "location" in cols else "")
    ch = d[cols["channel"]].astype(str).str.strip() if "channel" in cols else pd.Series("All", index=d.index)
    x = pd.DataFrame({"sku": key, "item": item, "channel": ch, "week_start": date.dt.to_period("W-SUN").dt.start_time, "cases": qty})
    x = x.dropna(subset=["week_start", "cases"])
    x = x.groupby(["sku", "item", "channel", "week_start"], as_index=False)["cases"].sum()
    dates = pd.date_range(x["week_start"].min(), x["week_start"].max(), freq="W-MON")
    # complete grid: missing weeks = 0 sales (from each item's first sale)
    full = []
    for (k, it, c), g in x.groupby(["sku", "item", "channel"]):
        s = g.set_index("week_start")["cases"].reindex(dates, fill_value=0.0)
        s = s[s.index >= g["week_start"].min()]
        full.append(pd.DataFrame({"sku": k, "item": it, "channel": c, "week_start": s.index, "cases": s.values}))
    x = pd.concat(full, ignore_index=True)
    widx = {t: i for i, t in enumerate(dates)}
    x["week"] = x["week_start"].map(widx)
    T = len(dates)
    if T < test_weeks + 26:
        test_weeks = max(8, T // 3)
    x["period"] = np.where(x["week"] >= T - test_weeks, "future", "history")
    # item master
    sk = x.groupby("sku", as_index=False)["item"].first()
    if items is not None:
        it = items.copy()
        it.columns = [str(c).strip() for c in it.columns]
        icol = dict(cols.get("items", {}))
        tk = set(icol.values())
        for role in ("item", "value", "weight", "lead_time", "lead_time_sd", "shelf_life", "category"):
            if role not in icol:
                g = _guess(it.columns, role, tk)
                if g:
                    icol[role] = g
                    tk.add(g)
        it = it.rename(columns={v: k for k, v in icol.items()})
        it["item"] = it["item"].astype(str).str.strip()
        for c in ("value", "weight", "lead_time", "lead_time_sd", "shelf_life"):
            if c in it:
                it[c] = to_number(it[c])
        sk = sk.merge(it.drop_duplicates("item"), on="item", how="left")
    sk["case_value_tl"] = sk["value"].fillna(1.0) if "value" in sk else 1.0
    sk["case_kg"] = sk["weight"].fillna(1.0) if "weight" in sk else 1.0
    sk["lt_mean_wk"] = (sk["lead_time"].fillna(lead_time_wk) if "lead_time" in sk else lead_time_wk)
    sk["lt_mean_wk"] = sk["lt_mean_wk"].clip(lower=1).round().astype(int)
    sk["lt_sd_wk"] = sk["lead_time_sd"].fillna(lead_time_sd) if "lead_time_sd" in sk else lead_time_sd
    sk["shelf_life_wk"] = sk["shelf_life"].fillna(999) if "shelf_life" in sk else 999
    sk["category"] = sk["category"].fillna("All") if "category" in sk else "All"
    sk = sk[["sku", "category", "case_value_tl", "case_kg", "lt_mean_wk", "lt_sd_wk", "shelf_life_wk"]]
    net = {"sku": sk, "demand": x[["sku", "channel", "week", "cases", "period"]], "dates": dates,
           "weeks_history": T - test_weeks, "weeks_future": test_weeks, "columns": cols,
           "value_known": items is not None and "value" in (items.columns if items is not None else []),
           "current_cover": current_cover}
    return net


# --------------------------------------------------------------------------- 2. segmentation and policy
def segment(net):
    h = net["demand"][net["demand"]["period"] == "history"]
    wk = h.groupby(["sku", "week"])["cases"].sum().unstack()
    last = wk.iloc[:, -min(52, wk.shape[1]):]
    s = net["sku"].set_index("sku").copy()
    s["mean_wk"] = last.mean(axis=1)
    s["sd_wk"] = last.std(axis=1)
    s["cv"] = s["sd_wk"] / s["mean_wk"]
    s["annual_value_tl"] = s["mean_wk"] * 52 * s["case_value_tl"]
    s = s.sort_values("annual_value_tl", ascending=False)
    cum = s["annual_value_tl"].cumsum() / s["annual_value_tl"].sum()
    s["ABC"] = np.where(cum <= .80, "A", np.where(cum <= .95, "B", "C"))
    s.iloc[0, s.columns.get_loc("ABC")] = "A"
    s["XYZ"] = np.where(s["cv"] < .25, "X", np.where(s["cv"] < .5, "Y", "Z"))
    s["class"] = s["ABC"] + s["XYZ"]
    s = s[s["mean_wk"] > 0]
    s.attrs["current_cover"] = net.get("current_cover", CURRENT_COVER_WEEKS)
    vk = net.get("value_known", True)
    stock_guess = float((s["mean_wk"] * 3 * s["case_value_tl"]).sum())
    scale = 1e6 if stock_guess >= 2e6 else (1e3 if stock_guess >= 2e3 else 1.0)
    s.attrs["scale"] = scale
    s.attrs["unit"] = ({1e6: "TL m", 1e3: "TL k", 1.0: "TL"} if vk else {1e6: "m units", 1e3: "k units", 1.0: "units"})[scale]
    return s


def _k_for_fill(fill, demand_per_cycle, sigma):
    """Safety factor k such that expected shortage per cycle = (1 - fill) x demand per cycle (normal loss function)."""
    N = NormalDist()
    target = (1 - fill) * demand_per_cycle / max(sigma, 1e-9)
    lo, hi = -2.0, 5.0
    for _ in range(60):
        k = (lo + hi) / 2
        loss = N.pdf(k) - k * (1 - N.cdf(k))
        lo, hi = (k, hi) if loss > target else (lo, k)
    return hi


def policies(seg, fill_target=None):
    ft = fill_target or FILL_TARGET
    R = ASSUMPTIONS["review period, weeks"]
    p = seg.copy()
    p.attrs = dict(seg.attrs)
    p.attrs["fill_target"] = dict(ft)
    p["target_service"] = p["class"].map(ft)
    L = p["lt_mean_wk"]
    p["sigma_LR"] = np.sqrt((L + R) * p["sd_wk"] ** 2 + p["mean_wk"] ** 2 * p["lt_sd_wk"] ** 2)
    p["z"] = [_k_for_fill(f, m * R, s) for f, m, s in zip(p["target_service"], p["mean_wk"], p["sigma_LR"])]
    p["safety_stock"] = (p["z"] * p["sigma_LR"]).clip(lower=0)
    p["order_up_to_new"] = p["mean_wk"] * (L + R) + p["safety_stock"]
    p["order_up_to_current"] = p["mean_wk"] * p.attrs.get("current_cover", CURRENT_COVER_WEEKS)
    return p


def policy_table(p):
    g = p.groupby("class").agg(skus=("class", "size"), target_service=("target_service", "first"),
                               avg_cv=("cv", "mean"),
                               safety_weeks=("safety_stock", lambda x: (x / p.loc[x.index, "mean_wk"]).mean()),
                               new_cover_weeks=("order_up_to_new", lambda x: (x / p.loc[x.index, "mean_wk"]).mean()))
    g["current_cover_weeks"] = p.attrs.get("current_cover", CURRENT_COVER_WEEKS)
    return g.round({"target_service": 4, "avg_cv": 2, "safety_weeks": 2, "new_cover_weeks": 2})


# --------------------------------------------------------------------------- 3. simulation
def frontier(net, p, covers=None, shifts=(60, 40, 25, 15, 10, 6, 3, 1.5, 1.0, 0.5)):
    """Stock needed vs. fill rate achieved: one-size cover rules vs. the segmented policy at several service levels.
    shift m scales every class's allowed shortfall: target = 1 - m x (1 - base target)."""
    cc = p.attrs.get("current_cover", CURRENT_COVER_WEEKS)
    covers = covers or sorted({round(cc * f, 2) for f in (0.75, 0.83, 0.92, 1.0, 1.17, 1.33, 1.5)})
    base = p.attrs.get("fill_target", FILL_TARGET)
    rows = []
    for c in covers:
        q = p.copy()
        q["order_up_to_current"] = q["mean_wk"] * c
        r, _ = simulate(net, q, "current")
        rows.append({"policy": "One size for all SKUs", "setting": f"{c:g} weeks", "fill %": 100 * r["served"].sum() / r["demand"].sum(),
                     "stock value (m)": r["avg_stock_value_tl"].sum() / p.attrs.get("scale", 1e6)})
    seg = p.drop(columns=["z", "safety_stock", "order_up_to_new", "order_up_to_current", "target_service", "sigma_LR"])
    seg.attrs = dict(p.attrs)
    for m in shifts:
        ft = {k: max(0.5, 1 - m * (1 - v)) for k, v in base.items()}
        q = policies(seg, ft)
        r, _ = simulate(net, q, "new")
        rows.append({"policy": "Segmented (ABC/XYZ)", "setting": f"x{m:g} shortfall", "fill %": 100 * r["served"].sum() / r["demand"].sum(),
                     "stock value (m)": r["avg_stock_value_tl"].sum() / p.attrs.get("scale", 1e6)})
    f = pd.DataFrame(rows)

    def stock_at(policy, fill):
        g = f[f["policy"] == policy].sort_values("fill %")
        return float(np.interp(fill, g["fill %"], g["stock value (m)"], left=np.nan, right=np.nan))   # never extrapolate

    def fill_at(policy, stock):
        g = f[f["policy"] == policy].sort_values("stock value (m)")
        return float(np.interp(stock, g["stock value (m)"], g["fill %"], left=np.nan, right=np.nan))
    cc = p.attrs.get("current_cover", CURRENT_COVER_WEEKS)
    cur = f[(f["policy"] == "One size for all SKUs") & (f["setting"] == f"{cc:g} weeks")].iloc[0]
    same_fill = stock_at("Segmented (ABC/XYZ)", cur["fill %"])
    headline = {"current fill %": cur["fill %"], "current stock (m)": cur["stock value (m)"],
                "segmented stock for the same fill (m)": same_fill,
                "stock saving at the same fill (%)": 100 * (1 - same_fill / cur["stock value (m)"]),
                "segmented fill with the same stock (%)": fill_at("Segmented (ABC/XYZ)", cur["stock value (m)"]),
                "unit": p.attrs.get("unit", "TL m")}
    return f.round(2), {k: (round(v, 2) if isinstance(v, (int, float, np.floating)) else v) for k, v in headline.items()}


def simulate(net, p, rule, seed=11, S_matrix=None):
    """52 weeks, weekly review, order-up-to, random lead times, lost sales, FIFO ageing (waste past shelf life).
    rule: 'current' or 'new'. S_matrix (items x weeks): a different order-up-to level every week, e.g. from a forecast."""
    rng = np.random.default_rng(seed)
    fut = net["demand"][net["demand"]["period"] == "future"]
    dem = fut.groupby(["sku", "week"])["cases"].sum().unstack().reindex(p.index).fillna(0)
    by_ch = fut.pivot_table(index=["sku", "channel"], columns="week", values="cases", aggfunc="sum")
    W = dem.shape[1]
    S = p["order_up_to_new" if rule == "new" else "order_up_to_current"].values
    SM = np.repeat(S[:, None], W, axis=1) if S_matrix is None else np.asarray(S_matrix)
    S = SM[:, 0]
    n = len(p)
    shelf = p["shelf_life_wk"].values
    lt_m, lt_s = p["lt_mean_wk"].values, p["lt_sd_wk"].values
    cohorts = [[(S[i], 0)] for i in range(n)]   # (quantity, age in weeks)
    pipeline = [dict() for _ in range(n)]       # arrival week -> quantity
    served = np.zeros((n, W)); lost = np.zeros((n, W)); inv_end = np.zeros((n, W)); waste = np.zeros((n, W))
    D = dem.values
    for w in range(W):
        for i in range(n):
            q = pipeline[i].pop(w, 0.0)
            if q:
                cohorts[i].append((q, 0))
            need = D[i, w]
            new = []
            for qty, age in cohorts[i]:            # FIFO: oldest first
                take = min(qty, need)
                need -= take
                served[i, w] += take
                if qty - take > 1e-9:
                    new.append((qty - take, age))
            lost[i, w] = need
            aged = []
            for qty, age in new:
                if age + 1 > shelf[i]:
                    waste[i, w] += qty
                else:
                    aged.append((qty, age + 1))
            cohorts[i] = aged
            on_hand = sum(q for q, _ in aged)
            inv_end[i, w] = on_hand
            pos = on_hand + sum(pipeline[i].values())
            order = max(0.0, SM[i, w] - pos)
            if order > 0:
                L = max(1, int(round(rng.normal(lt_m[i], lt_s[i]))))
                pipeline[i][w + L] = pipeline[i].get(w + L, 0.0) + order
    val = p["case_value_tl"].values[:, None]
    hold = ASSUMPTIONS["inventory holding cost, % of value per year"] / 100 / 52
    res = pd.DataFrame({
        "demand": D.sum(1), "served": served.sum(1), "lost": lost.sum(1),
        "avg_stock_cases": inv_end.mean(1), "avg_stock_value_tl": (inv_end * val).mean(1),
        "waste_value_tl": (waste * val).sum(1), "holding_cost_tl": (inv_end * val * hold).sum(1),
        "lost_sales_value_tl": (lost * val).sum(1)}, index=p.index)
    res["fill_rate"] = res["served"] / res["demand"]
    # channel fill: stock-outs shared in proportion to each channel's demand that week
    ch_fill = {}
    share_lost = pd.DataFrame(lost / np.maximum(D, 1e-9), index=p.index, columns=dem.columns)
    for ch in sorted(by_ch.index.get_level_values("channel").unique()):
        d = by_ch.xs(ch, level="channel").reindex(p.index).fillna(0)
        ch_fill[ch] = 1 - (d * share_lost).values.sum() / d.values.sum()
    return res, ch_fill


def compare(net, p):
    out, detail = {}, {}
    unit = p.attrs.get("unit", "TL m")
    for rule in ("current", "new"):
        r, ch = simulate(net, p, rule)
        detail[rule] = r
        weekly_demand_val = (r["demand"] * p["case_value_tl"]).sum() / net["weeks_future"]
        out[rule] = {"case fill rate %": 100 * r["served"].sum() / r["demand"].sum(),
                     **({f"fill rate {k} %": 100 * v for k, v in ch.items()} if len(ch) > 1 else {}),
                     f"average stock value ({unit})": r["avg_stock_value_tl"].sum() / p.attrs.get("scale", 1e6),
                     "days of cover": 7 * r["avg_stock_value_tl"].sum() / weekly_demand_val,
                     f"waste, expired stock ({unit} / yr)": r["waste_value_tl"].sum() / p.attrs.get("scale", 1e6),
                     f"holding cost ({unit} / yr)": r["holding_cost_tl"].sum() / p.attrs.get("scale", 1e6),
                     f"lost sales ({unit} / yr)": r["lost_sales_value_tl"].sum() / p.attrs.get("scale", 1e6)}
    cc = p.attrs.get("current_cover", CURRENT_COVER_WEEKS)
    t = pd.DataFrame(out).rename(columns={"current": f"Current: {cc:g} weeks for every SKU", "new": "Segmented policy"})
    t = t[(t.abs().sum(axis=1) > 0)]                       # drop rows that are zero for both (e.g. no expired stock)
    t["change"] = t.iloc[:, 1] - t.iloc[:, 0]
    by_class = pd.DataFrame({rule: detail[rule].join(p["class"]).groupby("class")[["served", "demand"]].apply(
        lambda g: 100 * g["served"].sum() / g["demand"].sum()) for rule in detail}).rename(
        columns={"current": "fill % current", "new": "fill % segmented"})
    by_class["stock value change %"] = 100 * (
        detail["new"].join(p["class"]).groupby("class")["avg_stock_value_tl"].sum()
        / detail["current"].join(p["class"]).groupby("class")["avg_stock_value_tl"].sum() - 1)
    return t.round(2), by_class.round(1), detail


# --------------------------------------------------------------------------- 4. distribution model
def distribution(net, allow_izmir=False, allow_crossdock=False, assumptions=None):
    """Mixed-integer model: every (region, channel) flow is served by exactly one site; sites have capacity;
    optional sites have a weekly fixed cost. Minimises weekly transport + handling + fixed cost."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    A = {**ASSUMPTIONS, **(assumptions or {})}
    h = net["demand"][net["demand"]["period"] == "history"]
    last = h[h["week"] >= h["week"].max() - 12]
    kg = net["sku"].set_index("sku")["case_kg"]
    tonnes_ch = (last.assign(t=last["cases"] * last["sku"].map(kg) / 1000).groupby("channel")["t"].sum() / 13)
    reg = net["regions"]
    flows = [(r, ch, tonnes_ch[ch] * s) for r, s in zip(reg["region"], reg["share"]) for ch in CHANNELS]
    sites = dict(DCS)
    if allow_izmir:
        sites["Izmir DC"] = "Izmir"
    if allow_crossdock:
        sites["Istanbul e-com cross-dock"] = "Istanbul"
    S = list(sites)
    F = len(flows)
    nx = F * len(S)
    cost = np.zeros(nx + len(S))
    allowed = np.ones(nx)
    for f, (r, ch, t) in enumerate(flows):
        for j, s in enumerate(S):
            k = f * len(S) + j
            city = sites[s]
            if s == "Istanbul e-com cross-dock":
                if ch != "E-commerce":
                    allowed[k] = 0
                rate, handle = A["e-commerce delivery via cross-dock, TL per tonne-km"], A["cross-dock handling, TL per tonne"]
            else:
                rate = A["e-commerce delivery, TL per tonne-km (small drops)"] if ch == "E-commerce" else A["delivery to traditional trade / retail, TL per tonne-km"]
                handle = A["DC handling, TL per tonne"]
            trunk = km(FACTORY, city) * A["trunk truck (factory->DC), TL per tonne-km"]
            cost[k] = t * (trunk + handle + rate * max(km(city, r), 15))
    fixed = {"Izmir DC": A["Izmir DC fixed cost, TL per week"], "Istanbul e-com cross-dock": A["e-com cross-dock fixed cost, TL per week"]}
    for j, s in enumerate(S):
        cost[nx + j] = fixed.get(s, 0.0)
    cons = []
    Aeq = np.zeros((F, nx + len(S)))
    for f in range(F):
        Aeq[f, f * len(S):(f + 1) * len(S)] = 1
    cons.append(LinearConstraint(Aeq, 1, 1))
    cap = A["DC capacity, tonnes per week"]
    Acap = np.zeros((len(S), nx + len(S)))
    for j, s in enumerate(S):
        for f, (_, _, t) in enumerate(flows):
            Acap[j, f * len(S) + j] = t
        Acap[j, nx + j] = -cap
    cons.append(LinearConstraint(Acap, -np.inf, 0))
    lb = np.zeros(nx + len(S)); ub = np.concatenate([allowed, np.ones(len(S))])
    for j, s in enumerate(S):                      # existing DCs are open
        if s in DCS:
            lb[nx + j] = 1
    res = milp(cost, constraints=cons, integrality=np.ones(nx + len(S)), bounds=Bounds(lb, ub))
    if not res.success:
        raise RuntimeError(res.message)
    x = res.x
    assign = []
    for f, (r, ch, t) in enumerate(flows):
        j = int(np.argmax(x[f * len(S):(f + 1) * len(S)]))
        s = S[j]
        assign.append({"region": r, "channel": ch, "tonnes_wk": t, "site": s, "km": km(sites[s], r),
                       "trunk_km": km(FACTORY, sites[s]), "cost_tl_wk": cost[f * len(S) + j]})
    a = pd.DataFrame(assign)
    open_sites = [S[j] for j in range(len(S)) if x[nx + j] > .5]
    summary = {"weekly cost (TL)": res.fun, "fixed cost (TL)": sum(fixed.get(s, 0) for s in open_sites),
               "sites open": ", ".join(open_sites),
               "average delivery distance (km)": (a["km"] * a["tonnes_wk"]).sum() / a["tonnes_wk"].sum(),
               "tonnes per week": a["tonnes_wk"].sum(),
               "share within 400 km (%)": 100 * a.loc[a["km"] <= 400, "tonnes_wk"].sum() / a["tonnes_wk"].sum()}
    return a, summary


def distribution_options(net, assumptions=None):
    rows, plans = {}, {}
    for name, iz, cd in [("A. 2 DCs (today)", False, False), ("B. + e-com cross-dock", False, True),
                         ("C. + Izmir DC", True, False), ("D. Optimiser chooses", True, True)]:
        a, s = distribution(net, iz, cd, assumptions)
        rows[name], plans[name] = s, a
    t = pd.DataFrame(rows).T
    base = t.loc["A. 2 DCs (today)", "weekly cost (TL)"]
    t["saving vs today (%)"] = (100 * (1 - t["weekly cost (TL)"].astype(float) / base)).round(1)
    return t, plans


def run_all(seed=7, net=None, with_distribution=True, fill_target=None, cover=None, assumptions=None):
    net = net or make_network(seed=seed)
    if cover:
        net = {**net, "current_cover": cover}
    p = policies(segment(net), fill_target)
    comp, by_class, detail = compare(net, p)
    dist, plans = distribution_options(net, assumptions) if with_distribution and "regions" in net else (None, None)
    fr, head = frontier(net, p)
    return {"net": net, "policy": p, "policy_table": policy_table(p), "comparison": comp, "by_class": by_class,
            "detail": detail, "distribution": dist, "plans": plans, "frontier": fr, "headline": head}


if __name__ == "__main__":
    r = run_all()
    pd.set_option("display.width", 200)
    print(r["headline"]); print(r["policy_table"]); print(r["comparison"]); print(r["distribution"])
