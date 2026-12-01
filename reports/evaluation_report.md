# PitchIQ Model Evaluation & Calibration Report

**Prepared:** 2026-12-01  
**Methodology:** Strict Time-based Splits (Train: <=2021 [208,042 balls], Val: 2022-2023 [35,775 balls], Holdout Test: >=2024 [51,915 balls])  
**Leakage Prevention:** Strictly causal pre-match `venue_par`, `batter_prior_*`, and `bowler_prior_*` features (prior matches only); categorical encoders fit solely on training rows.  
**Dataset Scope:** IPL T20 Open Data (295,732 deliveries across 1,243 matches)

---

## 1. Ball Outcome Foundation Model (Multiclass LightGBM)
The model predicts the 9-class probability distribution of the next IPL T20 delivery using match state, causal venue par, and causal batter/bowler skill priors.

### Calibration & Loss Verification on >=2024 Holdout Set
| Metric | PitchIQ Model | Empirical Train Baseline | Status |
|---|---|---|---|
| **Multiclass Log Loss** | **1.6345** | 1.6889 | **Beats Baseline (+3.22%)** |
| **Wicket Brier Score** | **0.04795** | 0.04823 | **Beats Baseline** |
| **Dot Ball Brier Score** | **0.18600** | 0.19501 | **Beats Baseline** |
| **Boundary Brier Score** | **0.16092** | 0.16602 | **Beats Baseline** |

---

## 2. Matchup Engine with Empirical Bayes Shrinkage
- Head-to-head lookup pairs indexed: **31,370** (shrinkage weight $M=30$ balls).

## 3. Historical Batter Milestones
- Parametric milestone profiles computed for **738** batters.
