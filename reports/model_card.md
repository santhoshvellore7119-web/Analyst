# PitchIQ Model Card: Ball Outcome Models

**Model Release**: v0.2.0  
**Artifacts**: Native LightGBM Boosters (`ball_outcome_model.txt` [IPL], `ball_outcome_model_odi.txt` [ODI], `ball_outcome_model_test.txt` [Test]) + JSON Metadata (`model_meta*.json`, `format_registry.json`, `player_priors.json`)  
**Training Date**: 2026-12-01  
**License**: Apache-2.0  

---

## 1. Model Scope & Honest Limitations
- **Trained LightGBM Formats**: Dedicated causal ball-outcome LightGBM models are trained and release-gate verified for **IPL T20**, **ODI**, and **Test** ball-by-ball archives from Cricsheet Open Data (ODC-By v1.0). Default inference (`ball_outcome_model.txt`) uses IPL T20 unless format-specific models are selected via `format_registry.json`.
- **Features (22 causal inputs)**: Match situation (`innings`, `over`, `ball`, `phase`, `current_score`, `wickets`, `balls_remaining`, `crr`, `target`, `runs_needed`, `rrr`), `batter_hand`, `bowler_type`, causal `venue_par`, causal **batter skill priors** (`sr`, `dot_pct`, `boundary_pct`, `out_pct`), and causal **bowler skill priors** (`econ`, `dot_pct`, `boundary_pct`, `wkt_pct`). Zero future-match leakage.
- **Non-ML & Unverified Components**:
  - `simulate_test_match()` is a **parametric geometric/normal Win/Draw/Loss estimator**, not driven by `ball_outcome_model_test.txt`.
  - `predict_top_scorer()` runs **coupled ball-by-ball lineup simulation** for T20/ODI (passing Test through a parametric Gamma fallback).
  - `ball_tracking.py` is a **deterministic 3D aerodynamic physics simulator** (`SIMULATED`); PitchIQ has **zero video/camera tracking**.

---

## 2. Dataset & Zero-Leakage Splitting Methodology
- **IPL Archive (`2008-04-18` to `2026-05-31`, 1,243 matches / 295,732 balls)**: Train `<=2021` (`208,042`), Val `2022–2023` (`35,775`), Holdout Test `>=2024` (`51,915`, 219 matches).
- **ODI Archive (`3,246` matches / `1,717,732` balls)**: Train `<=2021` (`1,198,079`), Val `2022–2023` (`245,689`), Holdout Test `>=2024` (`273,964`).
- **Test Archive (`929` matches / `1,788,188` balls)**: Train `<=2021` (`1,427,859`), Val `2022–2023` (`148,756`), Holdout Test `>=2024` (`211,573`).

---

## 3. Measured Holdout Benchmarks (`>= 2024`)

| Format / Model | Test Deliveries | Log Loss | Baseline Log Loss | Mean ECE | Max Slice ECE | Gates |
|---|---:|---:|---:|---:|---:|---|
| **IPL T20 (`ball_outcome_model.txt`)** | 51,915 | **1.6345** | 1.6889 (+3.22%) | **1.48%** | **2.45%** | **PASS** |
| **ODI (`ball_outcome_model_odi.txt`)** | 273,964 | **1.3056** | 1.3544 (+3.61%) | **0.26%** | **0.43%** | **PASS** |
| **Test (`ball_outcome_model_test.txt`)** | 211,573 | **1.0718** | 1.0937 (+2.01%) | **0.46%** | **0.58%** | **PASS** |
