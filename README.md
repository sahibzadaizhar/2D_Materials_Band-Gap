# 2D Materials Band-Gap & Electronic Phase Prediction

## Overview

This project builds a leakage-free machine learning workflow on **4,036 two-dimensional (2D) materials** (`2D_database_barrier_oxygen.csv`, split **3,228** stratified train / **808** holdout test) to classify metallic vs. non-metallic electronic phases and predict band gap (`Gap`, in eV). It pairs composition-aware and physical descriptors with ensemble benchmarking, probability-threshold calibration, and band-gap regime error analysis.

## What This Project Covers

* **Stoichiometry & Physical Feature Engineering:** Combines structural, thermodynamic, and electronic descriptors (`average_atomic_number`, `average_valence_number`, `average_electronegativity`, `HF`, `Ehull`, `thickness`, `uc_area`) with element indicators and formula-parsed atomic fractions.
* **Electronic Phase Classification & Threshold Sweep:** Benchmarks classifiers on `is_nonmetal` (`Gap > 1e-3 eV`) and sweeps probability thresholds (`0.25` to `0.80`) for two-stage band-gap gating.
* **Single-Stage, Two-Stage & Ensemble Regression:** Compares single-stage and two-stage `RandomForestRegressor` models against a `50/50` `RandomForestRegressor` + `HistGradientBoostingRegressor` blend (`project1_bandgap_blend_v2.joblib`) inside a `ColumnTransformer` + `SimpleImputer` pipeline.
* **Band-Gap Regime & Residual Diagnostics:** Evaluates test errors across electronic regimes (`Metal`, `Narrow`, `Medium`, `Wide`) and inspects largest residuals (`project1_bandgap_regime_mae.png`).

## Key Results (`n = 808` Holdout Test Set)

| Model / Strategy | Test MAE (eV) | Test RMSE (eV) | Test R² |
| :--- | :---: | :---: | :---: |
| **50/50 RF + HistGB Blend** | **0.4107** | **0.6183** | **0.7644** |
| Two-Stage RF (threshold = 0.65) | 0.4150 | 0.7083 | 0.6909 |
| Two-Stage RF (threshold = 0.50) | 0.4307 | 0.6994 | 0.6986 |
| Single-Stage RF | 0.4345 | 0.6553 | 0.7354 |

* **Regime Error Scaling (`50/50 RF + HistGB Blend`):** Error rises monotonically from metallic (`<= 1e-3 eV`: **MAE = 0.3049 eV**, **RMSE = 0.5215 eV**, `n = 257`) and narrow-gap (`0-1 eV`: **MAE = 0.3624 eV**, **RMSE = 0.5321 eV**, `n = 249`) to medium-gap (`1-3 eV`: **MAE = 0.4919 eV**, **RMSE = 0.6746 eV**, `n = 230`) and wide-gap (`> 3 eV`: **MAE = 0.6962 eV**, **RMSE = 0.9417 eV**, `n = 72`).
* **Physical Error Modes:** High-electronegativity halide and oxide entries (such as fluorinated or oxygen-bearing monolayers) account for several of the largest over-predictions, showing where summary compositional descriptors alone cannot resolve subtle electronic localization or metallic states.

## Why It Matters for 2D Materials Research

Fast machine learning models trained on lightweight structural and stoichiometric descriptors help screen and prioritize candidate 2D sheets before committing compute to expensive first-principles DFT calculations.
