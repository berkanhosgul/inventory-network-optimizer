# Inventory and Distribution Optimizer

How much stock does each product need, and which site should serve which region? The app compares one rule for all products with a policy by product class, then solves the distribution network.

![Stock against service](screenshots/optimizer.png)

## Results

| Test | Result |
|---|---|
| 40 synthetic Turkish networks | Median **26% less stock** at the same fill rate; 17% to 31% for 8 of 10 networks |
| Real weekly sales, 432 stock points, 3 test years | **43%, 17% and 21% less stock** at the same fill rate |
| Distribution network, 40 synthetic networks | An e-commerce cross-dock in Istanbul is chosen every time; median **2.5% lower** weekly cost |

The comparison rule is three weeks of stock for every item. In one of the 40 networks no tested policy had an equal fill rate, so it is left out of the stock result.

## How it works

1. Group items by value (ABC) and demand variability (XYZ).
2. Give each group a fill-rate target and calculate the safety stock that meets it.
3. Run both rules through the same 52 unseen weeks, with random lead times, lost sales and expiry.
4. Assign each region and channel to a site with a mixed-integer programme (SciPy, HiGHS).

You can change the cover rule, the fill-rate targets and the site costs, or upload your own demand file.

## Run it

```bash
git clone https://github.com/berkanhosgul/inventory-network-optimizer
cd inventory-network-optimizer
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install pytest && python -m pytest tests`

## Data

The Turkish network is synthetic: one factory, two distribution centres, 15 cities, three channels, 50 products. Every cost is an assumption listed in the app. The real sales are from Kaggle, *Store Sales - Time Series Forecasting* (Corporación Favorita, Ecuador). They are not in this repository; `evidence/real_data_test.py` repeats the test from your own download, and `evidence/robustness.py` repeats the 40 networks.

## Limits

- Three weeks of cover for every item is my assumption about current practice. A company with a better rule today would save less.
- The simulation has one stock point per item and does not share stock between sites.
- Distances are straight lines multiplied by 1.25.

## How it was built

I chose the problems, the data and the tests. The code was written together with Claude (Anthropic) and checked with the automated tests in `tests/`.

Aziz Berkan Hoşgül, Industrial Engineering, Izmir University of Economics. [github.com/berkanhosgul](https://github.com/berkanhosgul)
