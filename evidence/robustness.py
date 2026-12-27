"""Repeat the study on 40 different synthetic networks, so no conclusion rests on one lucky draw.
Run from the repository root:  python evidence/robustness.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inventory as I  # noqa: E402


def one(seed):
    net = I.make_network(seed=seed)
    h = I.frontier(net, I.policies(I.segment(net)))[1]
    d, _ = I.distribution_options(net)
    return {"seed": seed, "fill_today": h["current fill %"], "stock_saving_same_fill": h["stock saving at the same fill (%)"],
            "fill_same_stock": h["segmented fill with the same stock (%)"],
            "network_saving": d["saving vs today (%)"].max(), "best_network": d.loc["D. Optimiser chooses", "sites open"]}


if __name__ == "__main__":
    with ProcessPoolExecutor() as e:
        t = pd.DataFrame(e.map(one, range(1, 41)))
    t.to_csv(HERE / "robustness.csv", index=False)
    print(t.describe(percentiles=[.1, .5, .9]).round(2).to_string())
    print(t["best_network"].value_counts())
