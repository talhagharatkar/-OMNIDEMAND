
# OMNIDEMAND
### Industrial Demand Forecasting, Causal Econometrics & Decision Optimization Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Forecasting-green.svg)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![Research](https://img.shields.io/badge/Project-Research%20Grade-purple.svg)]()

**OMNIDEMAND** is an end-to-end, reproducible Python decision-support engine built on the Walmart M5 Forecasting Accuracy dataset.

It integrates demand forecasting, causal price elasticity estimation, hierarchical reconciliation, and stochastic inventory optimization into a unified research framework.

Unlike conventional forecasting systems, OMNIDEMAND evaluates not only predictive accuracy but also the economic and operational consequences of forecasting decisions.

> **Scientific Integrity:** All reported benchmark results come from executed experiments on real local Walmart M5 data. Operational costs, salvage values, MOQ, pack size, capacity, and disruption parameters are configurable scenario assumptions because the M5 dataset does not contain actual retail financial or supply-chain records.

---

## Table of Contents

- [Research Objective](#research-objective)
- [System Architecture](#system-architecture)
- [Core Features](#core-features)
- [Research Contributions](#research-contributions)
- [Benchmark Results](#benchmark-results)
- [Repository Structure](#repository-structure)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Running the Project](#running-the-project)
- [Interactive Dashboard](#interactive-dashboard)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)

---

## Research Objective

The primary objective of OMNIDEMAND is:

> Build an integrated system that combines demand uncertainty and price-response estimates to make better inventory and pricing decisions under operational constraints.

The framework separates four major analytical components:

1. **Predictive Accuracy:** Probabilistic demand forecasting.
2. **Causal Identification:** Estimation of price elasticity using Double Machine Learning.
3. **Hierarchical Coherence:** Reconciliation of forecasts across retail aggregation levels.
4. **Decision Optimization:** Inventory and pricing decisions under uncertainty and operational constraints.

---

## System Architecture

```mermaid
flowchart LR
    A["Walmart M5 Raw CSVs<br/>Sales, Calendar, Prices"]
    B["Data Pipeline & Lineage<br/>Polars + SHA-256 + Parquet"]
    C["Time-Aware Features<br/>Strict Lag / Rolling Shift"]
    D["Forecasting Engine<br/>PatchTST / LightGBM / SARIMAX"]
    E["Causal DML Engine<br/>Blocked-Time + EB & R-Learner"]
    F["Hierarchical Reconciliation<br/>BU / TD / MO / MinT"]
    G["Decision & Risk Optimizer<br/>PuLP MILP / SAA / CVaR"]
    H["Ablation & Stress Testing<br/>Regret vs Oracle"]
    I["Reports & Dashboard<br/>Streamlit"]

    A --> B
    B --> C
    C --> D
    C --> E
    D --> F
    D --> G
    E --> G
    F --> G
    G --> H
    H --> I
```

---

## Core Features

### 1. Data Engineering and Lineage

Module: `omnidemand.data`

- Supports Kaggle and Nixtla Walmart M5 dataset layouts.
- Distinguishes zero sales from missing observations.
- Implements cardinality-safe weekly price joins.
- Uses chunked processing for large datasets.
- Stores processed datasets in Snappy-compressed Parquet.
- Generates SHA-256 data manifests.
- Maintains row-count and data-lineage logs.

### 2. Time-Aware Feature Engineering

Module: `omnidemand.features`

Features include:

- Historical sales lags: 1, 7, 14, 28, 56 days.
- Historical price lags.
- Rolling statistics: 7, 28, 56 days.
- Trend ratios.
- Coefficient of variation.
- Demand intermittency.
- Cyclical calendar features.
- SNAP indicators.
- Event and holiday features.

Strict temporal shifting prevents future information from leaking into historical features.

### 3. Probabilistic Demand Forecasting

Module: `omnidemand.forecasting`

**PatchTST (PyTorch)**

- Channel-independent patching.
- Causal RevIN normalization.
- Transformer encoder.
- Monotonic multi-quantile prediction.
- Pinball loss optimization.
- Early stopping.
- Cosine learning-rate scheduling.
- CUDA support.

**LightGBM**

- Global direct multi-quantile forecasting.
- Horizon-aware modelling.
- Train-only categorical encoders.

**SARIMAX**

- Statistical forecasting baseline.
- Evaluated on a documented representative subset.
- Compared using identical origins, horizons, and series.

Evaluation metrics:

- Official M5 WRMSSE.
- MAE.
- RMSE.
- Pinball loss.
- P10–P90 coverage.
- Prediction interval width.
- Quantile crossing rate.

### 4. Causal Price Elasticity Estimation

Module: `omnidemand.causal`

Implements:

- Partially Linear Double Machine Learning.
- Blocked-time cross-fitting.
- Seven-day embargo gap.
- Cluster-robust standard errors.
- Naive OLS baseline.
- Log1p sales specification.
- Exact positive-sales log-log specification.
- Poisson Pseudo-Maximum Likelihood.

**Heterogeneous Elasticity Estimation**

Models price sensitivity as:

`ε(i,s) = f(category, store, price_regime)`

Methods:

- Multi-level Empirical Bayes partial pooling.
- Orthogonalized Ridge R-Learner.
- Cluster-bootstrap 95% confidence intervals.

Diagnostics:

- Control-set progression.
- Overlap checks.
- Future-price placebo test (+28 days).
- Cinelli-Hazlett omitted-variable-bias sensitivity.
- Robustness Value analysis.

### 5. Hierarchical Forecast Reconciliation

Module: `omnidemand.reconciliation`

Supports six aggregation levels:

- Item-Store.
- Department-Store.
- Category-Store.
- Store.
- State.
- Total.

Reconciliation methods:

- Bottom-Up.
- Top-Down.
- Middle-Out.
- MinT-Shrink.
- Non-negativity projection.
- Coherence auditing.
- 400-path correlated probabilistic quantile aggregation.

### 6. Decision and Risk Optimization

Modules: `omnidemand.optimization` and `omnidemand.experiments`

**Upgrade 2: Decision-Aware Regret**

Evaluates:

`Regret = Oracle Profit - Model Policy Profit`

**Upgrade 3: Chance-Constrained Optimization**

- Sample Average Approximation (SAA).
- Mixed Integer Linear Programming.
- PuLP CBC solver.
- Service-level probability constraints.

Objective:

`Maximize Expected Profit`

Subject to:

`P(Service Level >= α) >= β`

**Upgrade 4: Robust CVaR Optimization**

- Rockafellar-Uryasev CVaR formulation.
- 14 stress scenarios.
- Five adverse scenario families:
  - Demand shocks.
  - Elasticity misspecification.
  - Forecast spread inflation.
  - Supplier cuts.
  - Holding-cost spikes.

**Upgrade 5: Controlled Policy Ablation**

Compares six policies:

| Policy | Description |
|---|---|
| P0 | Baseline Heuristic |
| P1 | Deterministic Inventory-Only |
| P2 | Global Price Elasticity |
| P3 | Heterogeneous Price Elasticity |
| P4 | SAA Chance-Constrained |
| P5 | Robust CVaR |

All policies use identical experimental origins, scenarios, costs, salvage ratios, MOQ, pack size, shelf capacity, and budget assumptions.

---

## Benchmark Results

**Execution mode:** `dev`

**Dataset:** Real Walmart M5 Forecasting Accuracy data.

### Dataset Scale

| Dataset Component | Size |
|---|---:|
| Sales series | 30,490 |
| Historical days | 1,913 |
| Theoretical sales rows | 58,327,370 |
| Rows across 1,941 days | 59,181,090 |
| Sell-price records | 6,841,121 |
| Development series | 60 |
| Development observations | 43,800 |

Development panel characteristics:

- 9 stores.
- 7 departments.
- 3 categories.
- 3 states.
- 0 duplicate primary keys.
- 18.13% zero sales.
- 1.74% leading missing prices.

### 1. Forecasting Performance

Two rolling origins with a 28-day forecast horizon.

| Scope | Model | Series | WRMSSE | MAE | RMSE | Pinball |
|---|---|---:|---:|---:|---:|---:|
| Full dev | LightGBM | 60 | **0.7710** | 3.3075 | 4.9401 | 1.0486 |
| Full dev | PatchTST | 60 | 0.7977 | 3.3536 | 4.9582 | 1.0735 |
| Shared subset | LightGBM | 15 | **0.7425** | 2.8285 | 4.1816 | 0.8810 |
| Shared subset | SARIMAX | 15 | 0.7453 | 2.8952 | 4.1895 | 0.9102 |
| Shared subset | PatchTST | 15 | 0.7535 | 2.8326 | 4.1155 | 0.9065 |

P10–P90 coverage:

| Model | Coverage |
|---|---:|
| LightGBM (Full dev) | 79.0% |
| PatchTST (Full dev) | 82.7% |
| LightGBM (Shared subset) | 81.3% |
| SARIMAX (Shared subset) | 80.7% |
| PatchTST (Shared subset) | 81.9% |

### 2. Causal Price Elasticity

Blocked-time five-fold DML with a seven-day embargo.

| Estimator | Elasticity | 95% Confidence Interval |
|---|---:|---|
| Naive OLS | -0.1213 | [-0.2532, +0.0107] |
| DML-PLR | **-0.2908** | [-0.4216, -0.1599] |
| Poisson PML | -0.2796 | [-0.6101, +0.0510] |

DML diagnostics:

- Future-price placebo (+28 days): PASS.
- Robustness Value: 0.219.

**Heterogeneous Empirical Bayes Elasticities**

| Category | Elasticity | 95% CI |
|---|---:|---|
| FOODS | -0.370 | [-0.503, -0.237] |
| HOUSEHOLD | -0.280 | [-0.425, -0.134] |
| HOBBIES | -0.040 | [-0.118, +0.037] |

### 3. Decision-Aware Regret vs Oracle

Origin: `2016-03-27`

Salvage ratio: `85%`

| Model | WRMSSE | Realized Profit | Oracle Profit | Regret |
|---|---:|---:|---:|---:|
| LightGBM | **0.7140** | $33,974.90 | $36,379.56 | **$2,404.66** |
| SeasonalNaive | 1.0902 | $33,667.43 | $36,379.56 | $2,712.13 |
| PatchTST | 0.7831 | $33,470.16 | $36,379.56 | $2,909.40 |

LightGBM achieved 93.4% of oracle profit.

This experiment illustrates why forecasting accuracy alone is insufficient for operational decision-making.

### 4. Controlled Policy Ablation and Stress Testing

200 out-of-sample scenarios.

| Policy | Expected Profit | CVaR 20% | P(Service Level >= 85%) | Worst Stress CVaR |
|---|---:|---:|---:|---:|
| P0 Baseline | $24,636.97 | $19,858.19 | 75.0% | $11,144.87 |
| P1 Inv-Only | $22,253.42 | $18,651.15 | 36.5% | $9,062.58 |
| P2 Global Elast. | $26,763.48 | $22,583.33 | 36.0% | $12,521.55 |
| P3 Heterogeneous | $26,990.40 | $22,722.88 | 36.0% | $12,630.91 |
| **P4 SAA Chance** | **$31,060.21** | **$23,363.04** | **91.0%** | $14,371.66 |
| **P5 Robust CVaR** | $30,863.01 | $23,303.12 | **89.5%** | **$14,415.35** |

The chance-constrained and robust CVaR policies achieved the required 85% service-level target in the reported out-of-sample experiments.

---

## Repository Structure

```text
OMNIDEMAND/
│
├── README.md
├── PSEUDOCODE.md
├── requirements.txt
│
├── configs/
│   └── YAML configuration files
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── sample/
│
├── models/
│   ├── checkpoints/
│   └── artifacts/
│
├── scripts/
│   └── build_notebooks.py
│
├── src/
│   └── omnidemand/
│       ├── data/
│       ├── features/
│       ├── forecasting/
│       ├── causal/
│       ├── reconciliation/
│       ├── optimization/
│       ├── reporting/
│       ├── pipeline.py
│       ├── experiments.py
│       └── cli.py
│
└── tests/
```

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Polars, Pandas, NumPy |
| Machine Learning | LightGBM, Scikit-learn |
| Deep Learning | PyTorch, PatchTST |
| Statistical Modelling | SARIMAX, Statsmodels |
| Causal Inference | Double Machine Learning, R-Learner |
| Optimization | PuLP, CBC |
| Data Storage | Parquet, CSV |
| Visualization | Matplotlib, Streamlit |
| Testing | Pytest |
| Data Integrity | SHA-256 |

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/OMNIDEMAND.git

cd OMNIDEMAND
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Install the project in editable mode:

```bash
pip install -e .
```

### 4. Optional CUDA Installation

For GPU-enabled PatchTST training:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

---

## Dataset Setup

OMNIDEMAND uses the Walmart M5 Forecasting Accuracy dataset.

Download the dataset from:

- [Kaggle - M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
- [Nixtla DatasetsForecast](https://github.com/Nixtla/datasetsforecast)

Place the following files inside `data/raw/`:

```text
data/
└── raw/
    ├── sales_train_validation.csv
    ├── calendar.csv
    └── sell_prices.csv
```

**Important:** The raw Walmart dataset is not included in this repository.

---

## Running the Project

### 1. Run Automated Tests

```bash
pytest -v
```

### 2. Run Development Pipeline

Runs the end-to-end pipeline on 60 stratified active series.

```bash
python -m omnidemand.cli run --mode dev
```

### 3. Run Research Upgrades

Executes heterogeneous elasticity estimation, decision-aware regret, SAA optimization, CVaR, stress tests, and policy ablations.

```bash
python -m omnidemand.cli upgrades --mode dev
```

### 4. Run Full Benchmark

```bash
python -m omnidemand.cli run --mode full
```

**Note:** Full-scale execution requires substantially more RAM and computational resources than development mode.

---

## Interactive Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

The dashboard provides an interactive interface for exploring forecasting, causal inference, optimization, and experimental results.

All computations use locally stored artifacts.

No REST/OpenAPI server or external API keys are required.

---

## Limitations and Responsible Use

### Causal Identification

Double Machine Learning adjusts for observed confounders under assumptions including conditional exchangeability, positivity, and correct temporal specification.

The Walmart M5 dataset does not include several important variables:

- Promotions.
- Competitor pricing.
- Product display placement.
- Stockouts.

Therefore, estimated price elasticities should be interpreted as adjusted observational associations unless supported by valid instruments or randomized experiments.

### Scenario Assumptions

The following parameters are configurable scenario assumptions:

- Unit costs.
- Holding costs.
- Shortage penalties.
- Salvage ratios.
- Minimum order quantities.
- Pack sizes.
- Shelf capacity.
- Budgets.

Simulated profit improvements are not observed Walmart business outcomes.

### Computational Limitations

Full-scale execution across all 30,490 series requires more RAM and computational resources than development mode.

External full-scale benchmark claims should not be made until independently reproduced.

### Data and GitHub Hygiene

Do not commit large raw datasets, processed Parquet files, or model checkpoints directly to Git.

Use `.gitignore` and consider Git LFS or GitHub Releases for large artifacts.

---

## Future Improvements

Potential research extensions include:

- Full-scale M5 benchmark reproduction.
- Additional probabilistic forecasting architectures.
- Advanced causal identification strategies.
- More granular heterogeneous elasticity estimation.
- Multi-echelon inventory optimization.
- Real-world supply-chain cost calibration.
- Production deployment and monitoring.
- Expanded scenario generation and robustness analysis.

---

## Acknowledgements

This project builds upon the Walmart M5 Forecasting Accuracy benchmark and incorporates ideas from probabilistic forecasting, causal machine learning, hierarchical time-series reconciliation, and stochastic optimization.

Special thanks to the open-source Python ecosystem and the researchers whose work supports these methodologies.

---

## Project Documentation

For complete algorithmic and mathematical specifications, see:

- [PSEUDOCODE.md](PSEUDOCODE.md)
- [requirements.txt](requirements.txt)

---

**OMNIDEMAND — From Demand Forecasting to Decision Intelligence.**
