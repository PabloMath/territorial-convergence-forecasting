# Territorial Convergence: Ahead of the Impact — Forecasting Pipeline

End-to-end, leakage-safe spatiotemporal forecasting pipeline for the Kaggle competition **[Territorial Convergence: Ahead of the Impact](https://www.kaggle.com/competitions/territorial-convergence-ahead-of-impact)**.

## Problem Overview
Given monthly historical data up to **31 March 2025** across Colombia's **1,121 municipalities (33 departments)**, the goal is to forecast **1, 2, and 3 months ahead** (April–June 2025) across two distinct tasks:

1. **Disease Burden (47% weight):** Expected notified cases ($\ge 0$) for **Dengue (`g1`)** and **Malaria (`g2`)**, evaluated with **population-weighted RMSLE**.
2. **Emergency Occurrence (53% weight):** Probability (`[0, 1]`) of at least one affected person from **Floods (`h1`)**, **Mass Movements (`h2`)**, and **Windstorms/Hail (`h3`)**, evaluated with **Average Precision (AP)**.

All predictions are combined into the **Composite Anticipatory Skill Score (CASS)** relative to historical climatology (`0.000` = climatology, `1.000` = perfect forecast).

## Data & Key Challenges
* **Sources:** NASA POWER (monthly climate), INS–SIVIGILA (epidemiological surveillance), UNGRD (disaster records), and DANE/3iS (static/annual socioeconomic & hazard features).
* **Size:** `245,499` training rows (Jan 2007 – Mar 2025) and `3,363` test rows (`16,815` submission rows).
* **Known Caveats:** Full-month health reporting gap in **December 2024** (`1,121` missing values per health column) and rare-event imbalance in emergencies (`1%–11%` monthly occurrence).

## Validation & Modeling Strategy
* **Leakage-Safe Backtesting:** Expanding temporal validation anchored on **31 March** of prior years (`2021–2024`), simulating exact 1–3 month lead times with zero post-issue leakage.
* **Modeling Roadmap:**
  * Separate pipelines for count regression (`log1p` target with `sqrt(population)` weights aligned to weighted RMSLE) and rare-event ranking (binary classification optimized for AP).
  * Iterative comparison across **LightGBM, CatBoost, XGBoost**, and **PyTorch** sequence/tabular architectures.

## Project Structure
```text
territorial-convergence/
├── data/                   # Competition CSVs (gitignored)
├── notebooks/              # Exploratory analysis
├── src/
│   ├── __init__.py         # Package initializer
│   ├── eda_map.py          # Target distribution & seasonality statistical map
│   ├── features.py         # Leakage-safe Q1 lags, climate, regional & anomaly features
│   ├── make_submission.py  # Full-history training & validated Kaggle submission
│   ├── metrics.py          # Exact local replica of CASS & climatology
│   ├── train_lgbm.py       # 5-target regularized LightGBM backtest pipeline
│   ├── validation.py       # Expanding 31-March backtest (2021–2024)
│   ├── ensemble.py         # 65/35 LightGBM + CatBoost blending pipeline
│   ├── train_catboost.py   # 5-target CatBoost backtest with native categoricals
├── requirements.txt
└── README.md
```

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify local metric & baselines (Climatology = 0.0000, Persistence = 0.1426)
python -m src.validation

# Run LightGBM expanding backtest (2021–2024)
python -m src.train_lgbm

# Generate Kaggle submission
python -m src.make_submission
```

## Progress Log
| Iteration | Model / Description | Local CV (CASS) | Public LB (CASS) |
| :--- | :--- | :---: | :---: |
| `v0` | Starter Baseline (Climatology / Persistence) | `0.1426` | `0.16741` |
| `v1` | LightGBM (5 targets, `log1p` + `sqrt(pop)` weights, Q1 lags + climate) | `0.2212` | `0.22951` |
| `v2` | LightGBM (regional dept features, 6/12m climate windows, clim anomalies + L1/L2 reg) | `0.2316` | `0.22997` |
| `v3` | Ensemble: 65% LightGBM v2 + 35% CatBoost (log1p blend for diseases, prob blend for emergencies) | `0.2329` | `0.24582` |
| `v4` | Ensemble: LGBM + CatBoost + XGBoost (per-target weights) | `0.2337` | `0.23404` |
| `v5` | Ensemble: 65% LGBM + 35% CatBoost + dense climate features (`TDEW`, `RAD_SOLAR`, `ANOM_TMAX`) | `0.2336` | `0.24233` |
| `v6` | Ensemble: 65% LGBM + 35% CatBoost + 3-seed bagging (`[42, 1024, 2025]`, `subsample_freq=1`) | `0.2341` | `0.24097` |

### Key Engineering Findings (`v1` → `v2`)
* **Feature expansion without regularization hurt rare events:** Adding 6/12-month climate windows, departmental aggregates, and climatology anomalies initially dropped local CV from `0.2212` to `0.2192` due to overfitting on rare emergency targets (`h1`–`h3`, 2–5% positive rate).
* **Targeted regularization unlocked the gain:** Constraining tree complexity (`num_leaves=15`, `min_child_samples=100`, `reg_lambda=10.0`) on binary classifiers and `reg_lambda=5.0` on count regressors lifted local CV to **`0.2316` (`+0.0104`)**, improving all 5 targets (`h1` nearly doubled from `+0.0299` to `+0.0530`) and all 4 validation years (`2021–2024`).