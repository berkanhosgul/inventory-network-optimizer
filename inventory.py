"""
inventory.py: a stock policy for each class of product, tested by simulation
============================================================================
  1. ABC/XYZ segmentation of items (volume or value x demand variability)
  2. A stock policy per class: fill-rate target -> safety stock -> order-up-to level
         SS = k * sqrt((L + R) * sigma_D^2 + D^2 * sigma_L^2)
  3. A simulation on weeks the policy has never seen: one cover rule for all items vs. the policy by class
     (weekly review, random lead times, lost sales, expiry)

Works on real demand history only: see from_tables().
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from tables import dayfirst, norm, to_number

ASSUMPTIONS = {"inventory holding cost, % of value per year": 25, "review period, weeks": 1}
FILL_TARGET = {  # share of demand served from stock (fill rate)
    "AX": 0.995, "AY": 0.99, "AZ": 0.985, "BX": 0.985, "BY": 0.98, "BZ": 0.975, "CX": 0.965, "CY": 0.96, "CZ": 0.95,
}
CURRENT_COVER_WEEKS = 3.0  # comparison rule: order up to 3 weeks of average demand for every item


# --------------------------------------------------------------------------- 1. data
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
def frontier(net, p, covers=None, shifts=(60, 40, 25, 15, 10, 6, 3, 1.5, 1.0, 0.5, 0.25, 0.1, 0.03, 0.01)):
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
        rows.append({"policy": "Same weeks for all", "setting": f"{c:g} weeks", "fill %": 100 * r["served"].sum() / r["demand"].sum(),
                     "stock value (m)": r["avg_stock_value_tl"].sum() / p.attrs.get("scale", 1e6)})
    seg = p.drop(columns=["z", "safety_stock", "order_up_to_new", "order_up_to_current", "target_service", "sigma_LR"])
    seg.attrs = dict(p.attrs)
    for m in shifts:
        ft = {k: max(0.5, 1 - m * (1 - v)) for k, v in base.items()}
        q = policies(seg, ft)
        r, _ = simulate(net, q, "new")
        rows.append({"policy": "Policy by class", "setting": f"x{m:g} shortfall", "fill %": 100 * r["served"].sum() / r["demand"].sum(),
                     "stock value (m)": r["avg_stock_value_tl"].sum() / p.attrs.get("scale", 1e6)})
    f = pd.DataFrame(rows)

    def stock_at(policy, fill):
        g = f[f["policy"] == policy].sort_values("fill %")
        return float(np.interp(fill, g["fill %"], g["stock value (m)"], left=np.nan, right=np.nan))   # never extrapolate

    def fill_at(policy, stock):
        g = f[f["policy"] == policy].sort_values("stock value (m)")
        return float(np.interp(stock, g["stock value (m)"], g["fill %"], left=np.nan, right=np.nan))
    cc = p.attrs.get("current_cover", CURRENT_COVER_WEEKS)
    cur = f[(f["policy"] == "Same weeks for all") & (f["setting"] == f"{cc:g} weeks")].iloc[0]
    same_fill = stock_at("Policy by class", cur["fill %"])
    headline = {"current fill %": cur["fill %"], "current stock (m)": cur["stock value (m)"],
                "segmented stock for the same fill (m)": same_fill,
                "stock saving at the same fill (%)": 100 * (1 - same_fill / cur["stock value (m)"]),
                "segmented fill with the same stock (%)": fill_at("Policy by class", cur["stock value (m)"]),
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
                pipeline[i][w + 1 + L] = pipeline[i].get(w + 1 + L, 0.0) + order   # ordered at the end of week w, so L full weeks pass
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
    t = pd.DataFrame(out).rename(columns={"current": f"Current: {cc:g} weeks for every item", "new": "Policy by class"})
    t = t[(t.abs().sum(axis=1) > 0)]                       # drop rows that are zero for both (e.g. no expired stock)
    t["change"] = t.iloc[:, 1] - t.iloc[:, 0]
    by_class = pd.DataFrame({rule: detail[rule].join(p["class"]).groupby("class")[["served", "demand"]].apply(
        lambda g: 100 * g["served"].sum() / g["demand"].sum()) for rule in detail}).rename(
        columns={"current": "fill % current", "new": "fill % segmented"})
    by_class["stock value change %"] = 100 * (
        detail["new"].join(p["class"]).groupby("class")["avg_stock_value_tl"].sum()
        / detail["current"].join(p["class"]).groupby("class")["avg_stock_value_tl"].sum() - 1)
    return t.round(2), by_class.round(1), detail


def run_all(net, cover=None, fill_target=None):
    if cover:
        net = {**net, "current_cover": cover}
    p = policies(segment(net), fill_target)
    comp, by_class, detail = compare(net, p)
    fr, head = frontier(net, p)
    return {"net": net, "policy": p, "policy_table": policy_table(p), "comparison": comp, "by_class": by_class,
            "detail": detail, "frontier": fr, "headline": head}
