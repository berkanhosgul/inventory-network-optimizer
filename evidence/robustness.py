"""Where does the stock saving come from, and does it survive other lead times?

Four ways of setting the order-up-to level, on the same real store demand (432 store x category pairs):
  same weeks       S = c weeks of average demand, the same c for every pair
  one target       safety stock from each pair's own variability, one fill-rate target for all
  target by class  the same, with a higher target for large and steady pairs (ABC/XYZ)
  same safety factor   safety stock = k x sigma with the same k for every pair, so every pair has the same chance to run out.
Each rule is run over its whole range, so the comparison is always at the same fill rate.
    python evidence/robustness.py path/to/store-sales-time-series-forecasting.zip
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import inventory as I  # noqa: E402
from build_results import YEARS, load  # noqa: E402

CASES = {"1 week, reliable": (1, .3), "1 week, unreliable": (1, .8), "2 weeks, reliable": (2, .3), "2 weeks, unreliable": (2, .8), "3 weeks, unreliable": (3, .8)}
TARGETS = (.98, .985, .99)
SEEDS = 8
RULES = ("one target", "target by class", "same safety factor")


def simulate(D, S, lt, sd, seeds=SEEDS):
    """Weekly review, order-up-to S, random lead times, lost sales. D: items x weeks. Returns served and average stock per item."""
    n, W = D.shape
    served, stock = np.zeros(n), np.zeros(n)
    for k in range(seeds):
        L = np.maximum(1, np.rint(np.random.default_rng(100 + k).normal(lt, sd, (W, n)))).astype(int)   # same for every rule
        on, pipe = S.copy(), np.zeros((n, W + 25))
        for w in range(W):
            on = on + pipe[:, w]
            pipe[:, w] = 0
            s = np.minimum(on, D[:, w])
            on = on - s
            served += s
            stock += on
            pipe[np.arange(n), w + 1 + L[w]] += np.maximum(0, S - on - pipe.sum(1))
    return served / seeds, stock / seeds / W


def levels(net, lt, sd):
    """Order-up-to levels: rule -> one row per setting."""
    seg = I.segment(net)
    seg["lt_mean_wk"], seg["lt_sd_wk"] = lt, sd
    m, s = seg["mean_wk"].to_numpy(), np.sqrt((lt + 1) * seg["sd_wk"] ** 2 + seg["mean_wk"] ** 2 * sd ** 2).to_numpy()
    base = seg["class"].map(I.FILL_TARGET).to_numpy()
    short = np.geomspace(20, 1e-5, 32)
    k = lambda ft: np.array([I._k_for_fill(f, a, b) for f, a, b in zip(ft, m, s)])
    up = lambda ft: m * (lt + 1) + k(ft) * s       # may go below the average demand when the target is low
    return seg, {"same weeks": [m * c for c in np.linspace(lt + 1, lt + 11, 41)],
                 "one target": [up(np.full(len(m), 1 - .015 * q)) for q in short],
                 "same safety factor": [m * (lt + 1) + q * s for q in np.linspace(-.5, 5, 23)],
                 "target by class": [up(1 - np.minimum(.5, q * (1 - base))) for q in short]}


def stock_for(curve, target):
    f, s = curve
    o = np.argsort(f)
    return float(np.interp(target, f[o], s[o], left=np.nan, right=np.nan))


def main(path):
    d, out = load(path), {"pairs": 0, "seeds": SEEDS, "years": list(YEARS), "cases": {}}
    for case, (lt, sd) in CASES.items():
        pool = {}
        for y in YEARS:
            net = I.from_tables(d.loc[d["date"] <= y, ["date", "store_nbr", "family", "sales"]], columns={"item": "family", "location": "store_nbr", "qty": "sales", "date": "date"})
            seg, lev = levels(net, lt, sd)
            f = net["demand"][net["demand"]["period"] == "future"]
            D = f.groupby(["sku", "week"])["cases"].sum().unstack().reindex(seg.index).fillna(0).to_numpy()
            for rule, L in lev.items():
                r = [simulate(D, S, lt, sd) for S in L]
                pool.setdefault(rule, []).append((np.array([a for a, _ in r]), np.array([b for _, b in r]), D.sum(1), list(seg.index)))
        names = sorted(set().union(*(g[3] for g in pool["same weeks"])))
        out["pairs"] = N = len(names)
        for rule, g in pool.items():         # the same pairs in every year; a pair that was not sold yet counts as zero
            for j, (a, b, c, idx) in enumerate(g):
                at = [names.index(i) for i in idx]
                A, B, C = np.zeros((len(a), N)), np.zeros((len(a), N)), np.zeros(N)
                A[:, at], B[:, at], C[at] = a, b, c
                g[j] = (A, B, C)

        def curve(rule, pick=None, year=None):          # all years together, optionally on a resample of the pairs or for one year
            g = [(a[:, p], b[:, p], c[p]) for (a, b, c), p in zip(pool[rule], pick or [slice(None)] * 3)]
            g = g if year is None else [g[year]]
            return sum(a.sum(1) for a, _, _ in g) / sum(c.sum() for *_, c in g), sum(b.sum(1) for _, b, _ in g)
        rng, res = np.random.default_rng(3), {}
        for t in TARGETS:
            v = {r: stock_for(curve(r), t) for r in pool}
            draws = []
            for _ in range(400):
                pick = [rng.integers(0, N, N)] * 3      # the same pairs in all three years
                w = {r: stock_for(curve(r, pick), t) for r in pool}
                draws.append([100 * (1 - w[r] / w["same weeks"]) for r in RULES] + [100 * (1 - w["one target"] / w["target by class"])])
            q = np.nanquantile(draws, [.05, .95], axis=0).round(1)
            week = sum(c.sum() for *_, c in pool["same weeks"]) / 52
            res[f"{t:.1%}"] = {"weeks of stock": {r: round(x / week, 2) for r, x in v.items()},
                               "less stock than same weeks, %": {r: [round(100 * (1 - v[r] / v["same weeks"]), 1), *q[:, j].tolist()] for j, r in enumerate(RULES)},
                               "one target against target by class, %": [round(100 * (1 - v["one target"] / v["target by class"]), 1), *q[:, 3].tolist()]}
        out["cases"][case] = res
        out.setdefault("each year at 98%, one target against same weeks, %", {})[case] = {
            y: round(100 * (1 - stock_for(curve("one target", year=j), .98) / stock_for(curve("same weeks", year=j), .98)), 1) for j, y in enumerate(YEARS)}
        print(case, json.dumps(res), flush=True)
    (HERE.parent / "results/robustness.json").write_text(json.dumps(out, indent=1).replace("NaN", "null"))


if __name__ == "__main__":
    main(sys.argv[1])
