"""What is a better forecast worth in stock? Links this project to demand-forecasting-studio.

The order-up-to level follows a forecast: expected demand until the next order arrives + k x that pair's own past forecast error.
Four forecasts, same k for every pair, k moved over its whole range, compared at the same fill rate. Lead time 2 weeks, review every week.
Two rules without a forecast are shown as well: the same weeks of stock for every pair, and a fixed level with safety stock from own variability.
Forecast errors of the first 25 weeks set the safety stock, the next 52 weeks are the test.
    python evidence/forecast_value.py forecasts.parquet     (written by demand-forecasting-studio/evidence/benchmark.py --save)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = {"Last value": "last value", "Four-week average": "four-week average", "Theta (smoothing with half trend)": "Theta", "LightGBM": "LightGBM"}
L, WARM = 2, 25


def simulate(D, S, sd, seeds=6):
    """S: order-up-to level per pair and week. Lost sales, weekly review."""
    n, W = D.shape
    served, stock = np.zeros(n), np.zeros(n)
    for k in range(seeds):
        lt = np.maximum(1, np.rint(np.random.default_rng(200 + k).normal(L, sd, (W, n)))).astype(int)
        on, pipe = S[:, 0].copy(), np.zeros((n, W + 20))
        for w in range(W):
            on = on + pipe[:, w]
            pipe[:, w] = 0
            s = np.minimum(on, D[:, w])
            on = on - s
            served, stock = served + s, stock + on
            pipe[np.arange(n), w + 1 + lt[w]] += np.maximum(0, S[:, w] - on - pipe.sum(1))
    return served / seeds, stock / seeds / W


def main(path):
    d = pd.read_parquet(path)
    wide = lambda c: d.pivot_table(index=["family", "store_nbr"], columns="period", values=c, aggfunc="sum").sort_index()
    Y = wide("demand")
    ok = Y.notna().all(axis=1).to_numpy() & (Y.sum(axis=1).to_numpy() > 0)
    Y = Y.to_numpy()[ok]
    T, W = Y.shape[1], 52
    # at the end of week t the order must cover weeks t+1 .. t+L+1; the forecasts were made four weeks ahead, so all are known by then
    ahead = lambda A: sum(np.pad(A, ((0, 0), (0, j)), "edge")[:, j:] for j in range(1, L + 2))
    out = {"pairs": int(ok.sum()), "weeks": W, "lead time": L, "cases": {}}
    for case, sd in {"reliable": .3, "unreliable": .8}.items():
        curves = {}
        for col, name in METHODS.items():
            F = wide(col).to_numpy()[ok]
            err = np.sqrt(((ahead(Y) - ahead(F))[:, :WARM - L - 1] ** 2).mean(1) + (sd * Y[:, :WARM].mean(1)) ** 2)
            r = [simulate(Y[:, T - W:], np.maximum(0, ahead(F)[:, T - W:] + k * err[:, None]), sd) for k in np.linspace(-1, 9, 41)]
            curves[name] = (np.array([a for a, _ in r]), np.array([b for _, b in r]))
        # two rules without a forecast: a level fixed at the start of the year
        m = Y[:, :WARM].mean(1)
        sd_ = np.sqrt((L + 1) * Y[:, :WARM].var(1) + (sd * m) ** 2)
        flat = lambda lev: np.repeat(np.maximum(0, lev)[:, None], W, 1)
        for name, levels in {"same weeks for every item": [m * c for c in np.linspace(L + .5, L + 9, 35)], "fixed level, own variability": [m * (L + 1) + k * sd_ for k in np.linspace(-1, 9, 41)]}.items():
            r = [simulate(Y[:, T - W:], flat(v), sd) for v in levels]
            curves[name] = (np.array([a for a, _ in r]), np.array([b for _, b in r]))
        D = Y[:, T - W:].sum(1)

        def at(name, target, p=slice(None)):
            a, b = curves[name]
            f, s = a[:, p].sum(1) / D[p].sum(), b[:, p].sum(1) / D[p].sum() * W
            return float(np.interp(target, f, s, left=np.nan, right=np.nan))
        rng, res = np.random.default_rng(5), {}
        for t in (.98, .985, .99):
            q = [rng.integers(0, len(D), len(D)) for _ in range(400)]
            ci = lambda b: np.nanquantile([100 * (1 - at("LightGBM", t, p) / at(b, t, p)) for p in q], [.05, .95]).round(1).tolist()
            res[f"{t:.1%}"] = {"weeks of stock": {m: round(at(m, t), 2) for m in curves},
                               "LightGBM needs less stock than, %": {b: [round(100 * (1 - at("LightGBM", t) / at(b, t)), 1), *ci(b)] for b in ("same weeks for every item", "fixed level, own variability", "last value", "Theta")}}
        out["cases"][case] = res
    (Path(__file__).resolve().parents[1] / "results/forecast_value.json").write_text(json.dumps(out, indent=1).replace("NaN", "null"))
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
