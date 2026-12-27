"""Rebuild results/ from the original Kaggle download (Corporación Favorita, not redistributed here).
    python evidence/build_results.py path/to/store-sales-time-series-forecasting.zip"""
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inventory as I  # noqa: E402

FMCG = ["CLEANING", "HOME CARE", "PERSONAL CARE", "BEAUTY", "GROCERY I", "BEVERAGES", "DAIRY", "FROZEN FOODS"]
YEARS = ("2016-08-28", "2017-02-26", "2017-08-15")      # each test year ends here; the policy uses earlier weeks only
COVERS = (2.0, 2.5, 3.0, 3.5, 4.0)


def load(path):
    with zipfile.ZipFile(path) as z:
        d, s = pd.read_csv(z.open("train.csv")), pd.read_csv(z.open("stores.csv"))
    return d[d["family"].isin(FMCG) & (d["date"] >= "2014-01-01")].merge(s[["store_nbr", "city"]], on="store_nbr")


def one(job):
    d, end, cover = job
    net = I.from_tables(d.loc[d["date"] <= end, ["date", "store_nbr", "family", "sales"]], current_cover=cover,
                        columns={"item": "family", "location": "store_nbr", "qty": "sales", "date": "date"})
    r = I.run_all(net)
    return {"year": end, "cover": cover, "points": len(r["policy"]), "headline": r["headline"],
            "frontier": r["frontier"].to_dict("list"),
            "classes": r["policy_table"].join(r["by_class"]).round(3).reset_index().to_dict("list")}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 4)
    return int(x) if isinstance(x, np.integer) else x


if __name__ == "__main__":
    d = load(sys.argv[1])
    with ProcessPoolExecutor() as e:
        out = list(e.map(one, [(d, y, c) for y in YEARS for c in COVERS]))
    (ROOT / "results/stores.json").write_text(json.dumps(clean(out)))
    last = d[d["date"] > "2016-08-15"].groupby("city")["sales"].sum()
    (last / last.sum()).sort_values(ascending=False).round(4).rename("share").to_csv(ROOT / "results/city_demand.csv")
    for r in out:
        print(r["year"], r["cover"], r["headline"])
