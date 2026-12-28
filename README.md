# Inventory and Distribution Optimizer

[![tests](https://github.com/berkanhosgul/inventory-network-optimizer/actions/workflows/tests.yml/badge.svg)](https://github.com/berkanhosgul/inventory-network-optimizer/actions/workflows/tests.yml)

How much stock does each product need, and where should the warehouses stand? The app answers both with real sales data.

![Test results by year, and stock needed when the level follows a forecast](screenshots/optimizer.png)

## Results on real data

Weekly sales of 8 consumer goods families in 54 stores in Ecuador. All rules face the same weeks and deliveries, and are compared at the same share of demand served (fill rate).

**1. Stock that follows a good forecast works.** 384 store and family pairs, one test year, average lead time of two weeks, 98% of demand served:

<img src="screenshots/rules.png" width="560" alt="Weeks of stock needed by five rules to serve 98% of demand">

| Stock level set by | Weeks of stock, deliveries on time | Deliveries often early or late |
|---|---|---|
| **Machine learning forecast** | **0.88** | **1.29** |
| Same weeks of stock for every item | 0.97 | 1.43 |
| Theta forecast | 1.04 | 1.45 |
| Fixed level, safety stock from own variability | 1.06 | 1.46 |
| Last known value | 1.06 | 1.45 |

Between 98% and 99% service, the forecast from [demand-forecasting-studio](https://github.com/berkanhosgul/demand-forecasting-studio) needs **9% to 13% less stock** than the best same-weeks rule. Every 90% range is above zero.

**2. A safety stock formula alone depends on the year.** One fill-rate target for all pairs, against the same-weeks rule, 98% served, lead time one week: 79% less stock in the year of the 2016 earthquake, 14% less in the next year, 7% **more** in the calm third year.

**3. ABC/XYZ classes did not help.** Giving large and steady items a higher target needed the same stock as one target for all, or up to 6% more, in every lead-time case (`results/robustness.json`).

**4. Factory orders in Bangladesh, 40 products:** three weeks of stock already served 99.3% of orders, and the policy by class needed 3% more stock.

**5. Warehouses for 22 cities:** a second one in Guayaquil, next to one in Quito, cuts the average distance **from 114 to 44 km** per unit sold.

![Map of the 22 cities with warehouses in Quito and Guayaquil](screenshots/warehouses.png)

### Correction, December 2026

An earlier version of this page reported 43%, 17% and 21% less stock. The simulation let an order arrive one week too early, so a lead time of one week was almost no lead time. With the full lead time the same comparison gives 39% and 13% less, and 6% more in the last year. The test `test_order_waits_the_full_lead_time` now guards this.

## How it works

1. Each item gets an order-up-to level. It covers the demand until the next order arrives, plus safety stock: `k · √((L+R)·σ²demand + demand²·σ²lead time)`.
2. The level is set on past weeks only. Then a year of real demand runs through it, with weekly orders, random lead times and lost sales.
3. Each rule runs over its whole range of settings, so rules are compared at the same fill rate. Ranges come from redrawing the store and family pairs.
4. For the warehouses, every combination of cities is tried.

## Run it

```bash
git clone https://github.com/berkanhosgul/inventory-network-optimizer
cd inventory-network-optimizer
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install pytest && python -m pytest tests`

## Data

- **Store sales:** Kaggle, *Store Sales - Time Series Forecasting* (Corporación Favorita). The raw data cannot be shared here. `results/` holds the calculated results, and the scripts in `evidence/` rebuild them from your own download.
- **Factory orders:** *SupplyGraph*, A. T. Wasi, M. S. Islam and A. R. Akib, 2024, [arXiv:2401.15299](https://arxiv.org/abs/2401.15299). Included in `datasets/` under its own licence, GNU LGPL 2.1.

## Limits

- The data has no stock levels, prices or lead times. The simple rules and the lead times are my assumptions. Stock is counted in units.
- The factory file covers only 31 weeks.
- Distances are straight lines. Warehouse cost is not included, so the model cannot say how many warehouses are worth paying for.

## How it was built

I chose the problems, the data and the tests. The code was written together with Claude (Anthropic) and checked with the automated tests in `tests/`, which GitHub runs after every change.

Part of a set of four planning projects: [forecast](https://github.com/berkanhosgul/demand-forecasting-studio), [stock](https://github.com/berkanhosgul/inventory-network-optimizer), [supply risk](https://github.com/berkanhosgul/supply-chain-resilience) and a [planning agent](https://github.com/berkanhosgul/agentic-fmcg).

Aziz Berkan Hoşgül, Industrial Engineering, Izmir University of Economics. [github.com/berkanhosgul](https://github.com/berkanhosgul)
