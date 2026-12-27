# Inventory and Distribution Optimizer

How much stock does each product need, and where should the warehouses stand? The app answers both with real sales data.

![Stock against service](screenshots/optimizer.png)

## Results on real data

| Test | Result |
|---|---|
| Store sales in Ecuador: 424 stock points, 3 test years | **43%, 17% and 21% less stock** at the same fill rate, compared with 3 weeks of stock for every item |
| Same test against a tighter rule of 2.5 weeks | 32%, 11% and 4% less stock |
| Orders to a consumer goods factory in Bangladesh, 40 products | Only **3% less stock**. The simple rule already served 99.95% of orders |
| Warehouse locations for 22 cities in Ecuador | A second warehouse in Guayaquil, next to one in Quito, cuts the average distance **from 114 to 44 km** per unit sold |

A policy by product class helps most when demand is uneven and the simple rule holds a lot of stock. When the simple rule is already tight, it helps little.

## How it works

1. Group items by volume (ABC) and demand variability (XYZ).
2. Give each group a fill-rate target and calculate the safety stock that meets it.
3. Run both rules through the same weeks, which the policy has never seen, with random lead times and lost sales.
4. For the warehouses, try every combination of cities and keep the one with the shortest average distance.

## Run it

```bash
git clone https://github.com/berkanhosgul/inventory-network-optimizer
cd inventory-network-optimizer
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install pytest && python -m pytest tests`

## Data

- **Store sales:** Kaggle, *Store Sales - Time Series Forecasting* (Corporación Favorita). The raw data cannot be shared here. `results/` holds the calculated results, and `evidence/build_results.py` rebuilds them from your own download.
- **Factory orders:** *SupplyGraph*, A. T. Wasi, M. S. Islam and A. R. Akib, 2024, [arXiv:2401.15299](https://arxiv.org/abs/2401.15299). Included in `datasets/` under its own licence, GNU LGPL 2.1.

## Limits

- The data has no stock levels, prices or lead times. The simple rule (3 weeks for every item) and the lead time (about one week) are my assumptions.
- The factory file covers only 31 weeks.
- Distances are straight lines. Warehouse cost is not included, so the model cannot say how many warehouses are worth paying for.

## How it was built

I chose the problems, the data and the tests. The code was written together with Claude (Anthropic) and checked with the automated tests in `tests/`.

Aziz Berkan Hoşgül, Industrial Engineering, Izmir University of Economics. [github.com/berkanhosgul](https://github.com/berkanhosgul)
