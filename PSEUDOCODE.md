# OMNIDEMAND — End-to-End Algorithmic Pseudocode

> **Industrial Demand Forecasting, Causal Econometrics & Decision Optimization Engine**  
> Complete algorithmic blueprint matching the implementation under `src/omnidemand/`.

---

## 0. High-Level Pipeline Orchestration

```text
ALGORITHM OMNIDEMAND_PIPELINE(mode ∈ {"dev", "full"}, seed = 42)
INPUT:  Walmart M5 CSVs (sales_train_validation, calendar, sell_prices), YAML configs
OUTPUT: Forecasts, DML elasticities, coherent hierarchy, MILP policies, reports, dashboard artifacts

1.  SET_GLOBAL_SEED(seed) across Python, NumPy, PyTorch (deterministic CuDNN)
2.  DEVICE ← "cuda" IF torch.cuda.is_available() ELSE "cpu"

3.  // Stage 1: Data Engineering & Lineage
    (panel_path, validation_report, manifest) ← RUN_DATA_PIPELINE(mode)

4.  // Stage 2: Strictly Time-Aware Feature Engineering
    features_path ← BUILD_FEATURES(panel_path)

5.  IF mode == "full" THEN
        STOP and export partitioned Parquet panel & features
        // Never silently substitute a dev subset for the full 30,490-series panel
    END IF

6.  // Stage 3: Rolling-Origin Probabilistic Forecasting
    origins ← [max_date - (H + k * step) for k in 0..n_origins-1], sorted ascending
    (pt_preds, pt_info)   ← RUN_PATCHTST_ROLLING(panel, origins, H=28, Q={0.1, 0.5, 0.9})
    (lgb_preds, lgb_info) ← RUN_LIGHTGBM_ROLLING(features, origins, H=28, Q={0.1, 0.5, 0.9})
    (sx_preds, sx_info)   ← RUN_SARIMAX_ROLLING(panel_subset, origins, H=28)

    Evaluate PatchTST vs LightGBM on IDENTICAL full-panel series & origins (WRMSSE, MAE, RMSE, Pinball, Coverage)
    Evaluate PatchTST vs LightGBM vs SARIMAX on IDENTICAL subset series & origins

7.  // Stage 4: Causal Price Elasticity (Double Machine Learning)
    (causal_suite, residuals) ← RUN_FULL_CAUSAL_SUITE(features)
    cat_elasticities ← EMPIRICAL_BAYES_CATEGORY_DML(features, global_theta, global_se)
    (ovb_grid, RV)   ← OVB_SENSITIVITY(theta, se, y_res, d_res)

8.  // Stage 5: Hierarchical Reconciliation
    best_model ← argmin_m WRMSSE(m) among comparable full-panel models
    S ← BUILD_SUMMING_MATRIX(Item-Store → Dept-Store → Cat-Store → Store → State → Total)
    recon_suite ← EVALUATE_RECONCILIATION(S, best_preds, history)

9.  // Stage 6: Operational Optimization & Upgrades 1–5
    opt_suite ← RUN_OPTIMIZATION_SUITE(best_preds, panel, elasticity)
    het_res   ← ESTIMATE_HETEROGENEOUS_ELASTICITY(features)          // Upgrade 1
    regret    ← EVALUATE_DECISION_AWARE_REGRET(models, oracle)       // Upgrade 2
    ablation  ← RUN_CONTROLLED_ABLATION_LADDER(P0..P5, shared_OOS)   // Upgrades 3 & 5
    stress    ← RUN_5_FAMILY_STRESS_TESTS(P0..P5, 14 scenarios)      // Upgrade 4

10. // Stage 7: Artifact-Backed Reporting
    GENERATE_FIGURES_MODEL_CARD_AND_REPORTS(all saved artifacts)
END ALGORITHM
```

---

## 1. Data Ingestion, Validation & Safe Weekly Price Join

```text
ALGORITHM RUN_DATA_PIPELINE(mode)
INPUT:  sales_train_validation.csv, calendar.csv, sell_prices.csv
OUTPUT: Validated long Parquet panel, SHA-256 data manifest, validation report

1.  Record SHA-256 checksum & byte size of each raw CSV into manifest
2.  Load calendar.csv with explicit dtypes; parse `date`
    IF column `d` is absent (Nixtla M5 layout) THEN
        Assert calendar dates are strictly contiguous (all day_diff == 1)
        Synthesize d ← "d_1", "d_2", ..., "d_N"
    END IF
3.  Validate raw schemas (required ID cols, d_1..d_N, calendar cols, price cols)
4.  Profile theoretical full panel: N_series × N_days (30,490 × 1,913 = 58,327,370 rows)
5.  IF mode == "dev" THEN
        Score recent 180-day activity per series (nonzero_rate, mean_sales)
        Stratified round-robin sample `max_series` active series across (store_id, dept_id)
        Restrict to tail `tail_days` (730 days)
    END IF
6.  Load sell_prices lazily via Polars scan_csv filtered to relevant (item_id, wm_yr_wk)
    Assert/deduplicate key uniqueness on (store_id, item_id, wm_yr_wk)
7.  FOR EACH sales chunk (full panel uses chunked batching to bound RAM):
        long_df ← UNPIVOT(chunk, index=ID_COLS, on=day_cols, var="d", val="sales")
        is_sales_missing ← sales IS NULL        // Distinguish missing from zero!
        n0 ← ROW_COUNT(long_df)

        long_df ← LEFT_JOIN(long_df, calendar_df, on="d")
        ASSERT ROW_COUNT(long_df) == n0         // Prevent row multiplication

        snap_active ← state-specific SNAP indicator (snap_CA / snap_TX / snap_WI)
        long_df ← LEFT_JOIN(long_df, prices_df, on=(store_id, item_id, wm_yr_wk))
        ASSERT ROW_COUNT(long_df) == n0         // Enforce ≤1:1 weekly price join

        is_price_missing ← sell_price IS NULL
        log_sell_price   ← ln(sell_price) IF sell_price > 0 ELSE NULL
        Write Parquet chunk (snappy compression)
    END FOR
8.  Run panel integrity checks:
    - Primary key (item_id, store_id, date) uniqueness (0 duplicates)
    - Zero null dates & zero date gaps per series
    - Non-negative sales & positive prices when present
    - Hierarchy consistency: item→dept, item→cat, store→state are 1-to-1
9.  Save manifest.json and data_validation_report.json
END ALGORITHM
```

---

## 2. Strictly Time-Aware Feature Engineering

```text
ALGORITHM BUILD_FEATURES(panel, origin_cutoff_date = None)
INPUT:  Long panel sorted by (id, date)
OUTPUT: Feature table with explicit separation of forecast vs causal controls

1.  sales_src ← sales IF (origin_cutoff_date IS None OR date ≤ origin_cutoff_date) ELSE NULL
2.  Calendar & cyclical encodings:
    day_of_week, week_of_year, day_of_month, quarter, is_weekend, time_index
    dow_sin, dow_cos, woy_sin, woy_cos, has_event_1, has_event_2, snap_active
3.  Strictly backward sales lags inside each series:
    FOR L ∈ {1, 7, 14, 28, 56}:
        sales_lag_L ← SHIFT(sales_src, L) OVER id
4.  Materialize shifted series (shift = 1) to avoid nested window leakage:
    sales_shifted ← SHIFT(sales_src, 1) OVER id
    is_zero_shift ← (sales_shifted == 0)
    price_shifted ← SHIFT(sell_price, 1) OVER id
5.  FOR W ∈ {7, 28, 56}:
        sales_roll_mean_W ← ROLLING_MEAN(sales_shifted, W) OVER id
        sales_roll_std_W  ← ROLLING_STD(sales_shifted, W)  OVER id
    sales_zero_rate_28 ← ROLLING_MEAN(is_zero_shift, 28) OVER id
    sales_trend_ratio  ← sales_roll_mean_7 / (sales_roll_mean_28 + 1.0)
    sales_cv_28        ← sales_roll_std_28 / (sales_roll_mean_28 + 0.1)
6.  Price lags & relative price ratios:
    price_lag_{1,7,28}, price_roll_mean_28, price_roll_std_28
    price_pct_change_7d  ← (sell_price - price_lag_7) / price_lag_7
    price_rel_to_roll_28 ← sell_price / price_roll_mean_28
7.  Causal outcome transforms (clearly separated!):
    log1p_sales        ← ln(1 + sales)   // Semi-elasticity approximation for zeros
    log_sales_positive ← ln(sales) IF sales > 0 ELSE NULL
8.  ENFORCE causal control separation:
    EXCLUDE {sales, sales_lag_1, revenue, price_pct_change_1d,
             sales_roll_mean_7, sales_roll_std_7, sales_trend_ratio} from DML controls
END ALGORITHM
```

---

## 3. Demand Forecasting & Official M5 WRMSSE

### 3A. PatchTST Multi-Quantile Forecaster (`PyTorch`)

```text
ALGORITHM PATCHTST_FORWARD(x ∈ ℝ^{B×L}, L=96, H=28, P=16, stride=8, Q=3)
1.  // Causal RevIN instance normalization (lookback window ONLY — no future stats)
    μ ← MEAN(x, dim=-1),   σ ← CLAMP(STD(x, dim=-1), min=1e-5)
    x_norm ← (x - μ) / σ

2.  // Overlapping patching & Transformer encoder (channel-independent)
    patches ← UNFOLD(x_norm, size=P, step=stride)      // shape: (B, n_patches, P)
    tokens  ← Linear(P → d_model)(patches) + pos_embed
    encoded ← LayerNorm(TransformerEncoder(Dropout(tokens)))

3.  // Monotonic multi-quantile head (guarantees P10 ≤ P50 ≤ P90 by construction)
    raw ← Linear(n_patches * d_model → H * 3)(FLATTEN(encoded))
    p50 ← raw[..., 1]
    p10 ← p50 - softplus(raw[..., 0])
    p90 ← p50 + softplus(raw[..., 2])
    out ← STACK([p10, p50, p90], dim=-1) * σ + μ
    IF non_negative THEN out ← CLAMP(out, min=0)
    RETURN out

TRAINING:
    Loss: PinballLoss(y, q_hat, q) = MEAN_{b,h,q} max(q * (y - q_hat), (q - 1) * (y - q_hat))
    Optimizer: AdamW + CosineAnnealingLR + gradient clipping + early stopping on inner val tail
    Save best checkpoint (patchtst_best.pt)
```

### 3B. Global Direct Multi-Quantile LightGBM

```text
ALGORITHM LIGHTGBM_ROLLING(features, origins, H=28, Q={0.1, 0.5, 0.9})
FOR EACH origin t ∈ origins:
    Fit categorical integer encoders STRICTLY on train_slice (date ≤ t)
    Build direct (origin_i, horizon h → y_{i+h}) pairs for sampled horizons h ∈ train_horizons
    Drop any row where target_date > val_cutoff (zero target leakage)
    FOR EACH q ∈ {0.1, 0.5, 0.9}:
        Train LGBMRegressor(objective="quantile", alpha=q) with early stopping on inner val
        Predict on exact origin t for all eval horizons h = 1..28
    Sort (p10, p50, p90) & clip ≥ 0 to enforce monotonic non-negative quantiles
END FOR
```

### 3C. Statistical SARIMAX Baseline (Representative Subset)

```text
ALGORITHM SARIMAX_ROLLING(panel, origins, max_series, order=(1,1,1), seasonal=(1,0,1,7))
Select evenly spaced representative subset of series (clearly flagged as subset!)
FOR EACH origin t ∈ origins, EACH series i ∈ subset:
    Fit SARIMAX on last ≤365 days ending at t with non-constant exog [log_price, snap, event]
    Forecast 28 steps ahead with 80% confidence interval → (P10, P50, P90)
    On MLE convergence failure: seasonal-naive 7-day fallback ± 1.2816 * resid_std_28
    Clip ≥ 0 & enforce P10 ≤ P50 ≤ P90
Compare SARIMAX strictly against PatchTST & LightGBM evaluated on THE SAME subset!
```

### 3D. Official M5 WRMSSE Evaluation

```text
ALGORITHM COMPUTE_RMSSE(y_train, y_true, y_pred)
1. Strip leading zeros from y_train
2. scale ← MEAN((y_train[t] - y_train[t-1])^2)      // Naive 1-step in-sample MSE
3. mse_h ← MEAN((y_true - y_pred)^2)
4. RETURN sqrt(mse_h / scale)

ALGORITHM EVALUATE_WRMSSE(preds, history)
1. Compute dollar-sales weights w_{l,k} over last 28 days of history across all 12 M5 levels
2. FOR EACH hierarchy level l ∈ 1..12:
       Aggregate training history & forecast/actuals by level l
       WRMSSE_l ← SUM_k w_{l,k} * RMSSE(history_{l,k}, actual_{l,k}, pred_{l,k})
3. Overall WRMSSE ← MEAN_{l=1..12} WRMSSE_l
```

---

## 4. Causal Price Elasticity — Blocked-Time DML & Heterogeneity (Upgrade 1)

### 4A. Partially Linear DML (Chernozhukov et al., 2018)

```text
MODEL:  Y = θ * D + g(X) + ε,    D = m(X) + v
WHERE:  Y = log1p(sales)  [plus sensitivity: log(sales>0), Poisson PML log-link]
        D = log(sell_price)
        X = strictly pre-treatment controls (no same-day/post-treatment leakage!)

ALGORITHM ESTIMATE_PLR_DML(df, n_folds=5, embargo_days=7)
1. Partition unique sorted calendar dates into K contiguous blocks B_1..B_K
2. FOR k = 1..K:
       val_idx   ← rows with date ∈ [start(B_k), end(B_k)]
       train_idx ← rows with date ∉ [start(B_k) - embargo, end(B_k) + embargo]
       Fit scalers/encoders on train_idx ONLY
       Fit outcome nuisance   ĝ_k(X) ≈ E[Y | X] via LightGBM on train_idx
       Fit treatment nuisance m̂_k(X) ≈ E[D | X] via LightGBM on train_idx
       Store OOF predictions: y_hat[val_idx], d_hat[val_idx]
       Compute fold-level θ̂_k for stability diagnostics
3. Compute orthogonalized residuals:
       y_res ← Y - y_hat,    d_res ← D - d_hat
4. Neyman-orthogonal PLR estimator:
       θ̂ ← (d_res^T y_res) / (d_res^T d_res)
5. Cluster-robust SE over item_store_key clusters g = 1..G:
       score_i ← (y_res_i - θ̂ * d_res_i) * d_res_i
       J ← MEAN(d_res^2)
       Var(θ̂) ← [ G/(G-1) * SUM_g (SUM_{i∈g} score_i)^2 ] / (N * J)^2
       SE(θ̂) ← sqrt(Var(θ̂)),   95% CI ← θ̂ ± 1.96 * SE(θ̂)
6. Diagnostics:
   - Naive OLS comparison (flag sign reversals)
   - Overlap diagnostics (% series with price changes, residualized D distribution)
   - Control-set progression: minimal → base → full
   - Placebo test: replace D with future price D_{t+28} controlling for current D_t
   - Cinelli–Hazlett OVB sensitivity grid & Robustness Value (RV)
```

### 4B. Heterogeneous Price Elasticity `ε_{i,s} = f(category, store, price_regime)` (Upgrade 1)

```text
ALGORITHM ESTIMATE_HETEROGENEOUS_ELASTICITY(features)
1. Assign price_regime ∈ {"low", "medium", "high"} using within-category price tertiles
   (uses ONLY price values — never demand outcomes)
2. Obtain blocked-time OOF residuals (y_res, d_res) and global (θ̂_global, SE_global)
3. Multi-level Empirical Bayes Partial Pooling:
       For each category c:         compute (θ_raw, SE_raw) → shrink toward θ̂_global
       For each store s:            compute (θ_raw, SE_raw) → shrink toward θ̂_global
       For each price regime r:     compute (θ_raw, SE_raw) → shrink toward θ̂_global
       For each cell (c, s, r):     compute (θ_raw, SE_raw) → shrink toward θ̂_cat[c]
       Formula: w_prior = τ_prior / (τ_data + τ_prior)
                θ_pooled = w_prior * μ_prior + (1 - w_prior) * θ_raw
4. Orthogonalized R-Learner CATE (with cluster bootstrap SE/CI):
       Z ← OneHot(cat_id, store_id, price_regime)
       Φ ← [1, Z]
       Fit Ridge(α):  (y_res - θ̂_global * d_res) ~ (Φ ⊙ d_res) · β
       θ̂_R(i, s) ← θ̂_global + Φ_{i,s} · β
       Repeat B bootstrap resamples over item_store_key clusters → SE & 95% CI
```

---

## 5. Hierarchical Forecast Reconciliation

```text
HIERARCHY: Total ← State ← Store ← Cat-Store ← Dept-Store ← Item-Store (summing matrix S)

1. Bottom-Up:    ỹ = S · max(b̂, 0)
2. Top-Down:     b̃ = p_hist · Total_hat;    ỹ = S · max(b̃, 0)
3. Middle-Out:   Disaggregate Store_hat using within-store historical shares; ỹ = S · max(b̃, 0)
4. MinT-Shrink:  Σ̂ = (E E^T) / T    (from 1-step seasonal-naive residuals)
                 W = (1 - λ) * Σ̂ + λ * diag(Σ̂)
                 b̃ = (S^T W^{-1} S)^{-1} S^T W^{-1} ŷ
                 ỹ = S · max(b̃, 0)
5. Probabilistic Path Reconciliation (avoids invalidly summing independent quantiles):
                 Draw M = 400 correlated split-normal bottom samples b^(m) calibrated to (P10, P50, P90)
                 Clip b^(m) ≥ 0 and aggregate y^(m) = S · b^(m)
                 Extract empirical [P10, P50, P90] at every hierarchy node
6. Coherence Audit:
                 ASSERT MAX |ỹ - S · b̃| ≤ 1e-6  AND  MIN(ỹ) ≥ 0
```

---

## 6. Inventory & Pricing Optimization (Upgrades 2–5)

### 6A. Consistent Retail Profit Accounting & Price Response

```text
Demand response:   D_i(p_k) = D_{0,i} * clamp( (p_k / p_{0,i}) ^ ε_i , 0.25, 2.0 )
Available stock:   A_i      = init_inv_i + q_i          where q_i = pack_size * n_packs_i
Sold / Excess / Shortage:
    sold_i   = min(A_i, D_i)
    excess_i = max(A_i - D_i, 0)
    short_i  = max(D_i - A_i, 0)
Profit:
    Profit = Σ_i [ p_i * sold_i - cost_i * q_i + (salvage_i - hold_i) * excess_i - short_pen_i * short_i ]
```

### 6B. Decision-Aware Forecasting & Oracle Regret (Upgrade 2)

```text
ALGORITHM COMPUTE_REGRET(model_forecasts, realized_demand, params, ε)
1. Solve Oracle MILP using hindsight realized_demand (evaluation reference ONLY)
   → Profit_oracle
2. FOR EACH forecasting model m ∈ {LightGBM, PatchTST, SARIMAX, SeasonalNaive}:
       Solve deterministic MILP using m's P50 forecast → policy (q_m, p_m)
       Evaluate (q_m, p_m) against realized_demand → Profit_m
       Regret_m ← Profit_oracle - Profit_m
       Compare WRMSSE_m vs Regret_m (lower WRMSSE does NOT guarantee lower Regret!)
```

### 6C. Chance-Constrained SAA & Robust CVaR MILP (Upgrades 3 & 4)

```text
ALGORITHM SOLVE_SAA_CHANCE_CVAR_MILP(saa_demands ∈ ℝ^{S×N}, saa_el ∈ ℝ^{S×N}, params)
DECISION VARIABLES:
    n_packs_i ∈ ℤ_≥0           (integer pack count; q_i = pack_size * n_packs_i)
    y_ord_i   ∈ {0, 1}         (MOQ activation binary)
    z_{i,k}   ∈ {0, 1}         (discrete price option selector; Σ_k z_{i,k} = 1)
    sold_{s,i,k} ≥ 0           (scenario units sold under price option k)
    u_s       ∈ {0, 1}         (service-level violation indicator for scenario s)
    η ∈ ℝ, w_s ≥ 0             (Rockafellar–Uryasev CVaR auxiliary variables)

MAXIMIZE:
    (1 - λ) * (1/S) Σ_s Profit_s  +  λ * [ η - (1 / (S * τ)) Σ_s w_s ]
    // λ = 0   → P4: Risk-neutral SAA Chance-Constrained
    // λ = 0.45 → P5: Risk-averse Robust CVaR

SUBJECT TO:
    Σ_i cost_i * q_i ≤ budget_cap                      // Procurement budget
    init_inv_i + q_i ≤ shelf_cap_i                     // Shelf capacity
    MOQ * y_ord_i ≤ q_i ≤ M_i * y_ord_i                // Supplier MOQ
    sold_{s,i,k} ≤ D_{s,i,k} * z_{i,k}                 // Exact McCormick linearization
    Σ_k sold_{s,i,k} ≤ init_inv_i + q_i                // Inventory availability
    w_s ≥ η - Profit_s                                 // Tail shortfall linearization
    Σ_i Σ_k sold_{s,i,k} ≥ α * Σ_i Σ_k D_{s,i,k} z_{i,k} - M_sl * u_s
    Σ_s u_s ≤ floor((1 - β) * S)                       // P(SL ≥ α) ≥ β chance constraint

SOLVE via PuLP CBC (with documented constraint relaxation fallback if infeasible)
```

### 6D. Controlled Ablation Ladder & 5-Family Stress Tests (Upgrades 4 & 5)

```text
1. Generate 200 shared correlated OOS scenarios (separate seed from SAA training scenarios!)
2. Evaluate IDENTICAL scenarios, costs, salvage ratio, MOQ, pack size, shelf cap & budget across:
       P0: Baseline heuristic (P50 + 5-day buffer, fixed baseline price)
       P1: Deterministic MILP (inventory only, fixed price)
       P2: Deterministic MILP + global DML elasticity + discrete pricing
       P3: Deterministic MILP + heterogeneous EB elasticity + discrete pricing
       P4: SAA chance-constrained MILP (λ = 0, P(SL ≥ 85%) ≥ 80%)
       P5: Robust CVaR MILP (λ = 0.45, P(SL ≥ 85%) ≥ 80%)
3. Stress-test all 6 policies across 14 adverse scenarios (5 families):
       • Demand shocks: Nominal, +25% surge, -25% drop, heavy-tail Student-t(df=4)
       • Elasticity misspecification: 0×, 0.5×, 2×, sign flip
       • Forecast uncertainty inflation: 1.5×, 2.0× spread
       • Supplier disruptions: 20%, 40% delivered-order cut
       • Holding cost spikes: 2×, 3× holding cost
   Report Mean E[Profit], Mean CVaR(20%), Worst-Case CVaR, and Mean P(SL ≥ 85%).
```
