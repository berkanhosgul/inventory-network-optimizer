"""Test the stock policy on real weekly sales: Corporación Favorita (Ecuador), Kaggle "Store Sales - Time Series Forecasting".
The data cannot be redistributed. Download it yourself, then run from the repository root:
    python evidence/real_data_test.py path/to/store-sales-time-series-forecasting.zip"""
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inventory as I  # noqa: E402

FMCG = ["CLEANING", "HOME CARE", "PERSONAL CARE", "BEAUTY", "GROCERY I", "BEVERAGES", "DAIRY", "FROZEN FOODS"]

if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as z:
        d = pd.read_csv(z.open("train.csv"))
    d = d[d["family"].isin(FMCG) & (d["date"] >= "2014-01-01")]
    out = []
    for end in ("2016-08-28", "2017-02-26", "2017-08-15"):          # three different 52-week test years
        net = I.from_tables(d.loc[d["date"] <= end, ["date", "store_nbr", "family", "sales"]],
                            columns={"item": "family", "location": "store_nbr", "qty": "sales", "date": "date"})
        h = I.frontier(net, I.policies(I.segment(net)))[1]
        out.append({"52 weeks ending": end, "stock points": len(net["sku"]), "fill rate %": round(float(h["current fill %"]), 1),
                    "less stock at the same fill %": round(float(h["stock saving at the same fill (%)"]), 1)})
        print(out[-1])
    (HERE / "real_data_results.json").write_text(json.dumps(out, indent=1))
