# PitchIQ Model Card: Ball Outcome Model

**Model Release**: v0.2.0  
**Format**: Native LightGBM Booster (`ball_outcome_model.txt`) + JSON Metadata (`model_meta.json`)  
**Training Date**: 2026-12-01  
**License**: Apache-2.0  

---

## 1. Model Scope & Honest Limitations
- **Scope**: Trained exclusively on **IPL T20** ball-by-ball deliveries (Cricsheet Open Data, ODC-By v1.0). There are **no separately trained ODI or Test LightGBM models** in the default checkpoint.
- **Features (22 causal inputs)**: Match situation (`innings`, `over`, `ball`, `phase`, `current_score`, `wickets`, `balls_remaining`, `crr`, `target`, `runs_needed`, `rrr`), `batter_hand`, `bowler_type`, causal `venue_par`, causal **batter skill priors** (`sr`, `dot_pct`, `boundary_pct`, `out_pct`), and causal **bowler skill priors** (`econ`, `dot_pct`, `boundary_pct`, `wkt_pct`). This allows the model to differentiate star batters/bowlers from tailenders without data leakage.
- **Non-ML Components**:
  - `simulate_test_match()` is a **parametric geometric/normal statistical approximation**, not a ball-by-ball ML model.
  - `predict_top_scorer()` simulates **individual Gamma run distributions** parameterized by recent average, strike rate, and batting position (not a coupled 11-player innings simulation).
  - `ball_tracking.py` is a **deterministic 3D aerodynamic physics simulator** from manual/radar parameters; it has **no video/camera tracking**.

---

## 2. Dataset & Zero-Leakage Splitting Methodology
- **Training Set (Seasons <= 2021)**: 208,042 deliveries
- **Validation Set (Seasons 2022–2023)**: 35,775 deliveries (early stopping only)
- **Holdout Test Set (Seasons >= 2024)**: 51,915 deliveries (strictly unseen during training and prior calculation)
- **Leakage Prevention**: Every match's `venue_par`, `batter_prior_*`, and `bowler_prior_*` values are computed strictly from **earlier completed matches** (`.shift(1)` cumulative sums shrunk toward training global means). Categorical encoders are fit only on `<= 2021` training rows.

---

## 3. Evaluation Benchmarks (Holdout >= 2024)

| Metric | PitchIQ Model | Empirical Train Baseline | Delta |
|---|---|---|---|
| **Multiclass Log Loss** | **1.6345** | 1.6889 | **+3.22%** |
| **Wicket Brier Score** | **0.04795** | 0.04823 | -0.00028 |
| **Dot Ball Brier Score** | **0.18600** | 0.19501 | -0.00901 |
| **Boundary Brier Score** | **0.16092** | 0.16602 | -0.00510 |
