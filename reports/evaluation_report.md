# PitchIQ Model Evaluation & Calibration Report

**Prepared:** 2026-12-08 | **Git Commit:** `unknown` | **Seed:** `42`  
**Data Version:** `cricsheet-ipl-2008-2026-sha256:e9a5e030702b` (`2008-04-18` to `2026-05-31`)  
**Methodology:** Strict Time-based Splits (Train: <=2021 [208,042 balls], Val: 2022-2023 [35,775 balls], Holdout Test: >=2024 [51,915 balls])  
**Leakage Prevention:** Strictly causal pre-match `venue_par`, `batter_prior_*`, and `bowler_prior_*` features (prior matches only); categorical encoders fit solely on training rows.  
**Dataset Scope:** Cricsheet IPL Open Data (2008-2026: 295,732 deliveries across 1,243 matches)

---

## 1. Ball Outcome Foundation Model & Release Gates (`all_passed=True`)
| Metric | PitchIQ Model | Empirical Train Baseline | Status |
|---|---|---|---|
| **Multiclass Log Loss** | **1.6344** | 1.6889 | **Beats Baseline (+3.23%, 95% CI -0.0581..-0.05151)** |
| **Mean ECE (%)** | **1.46%** | < 2.00% gate | **PASS** |
| **Max Slice ECE (%)** | **2.51%** | < 4.00% gate | **PASS** |
| **Wicket Brier Score** | **0.04792** | 0.04823 | **Beats Baseline** |
| **Dot Ball Brier Score** | **0.18616** | 0.19501 | **Beats Baseline** |
| **Boundary Brier Score** | **0.16091** | 0.16602 | **Beats Baseline** |
| **State-Only Ablation Log Loss** | **1.6344** | 1.6416 (13 state features) | **Skill Priors Lift CI -0.00867..-0.00585** |

---

## 2. Matchup Engine with Empirical Bayes Shrinkage
- Head-to-head lookup pairs indexed: **31,370** (shrinkage weight $M=30$ balls).

## 3. Historical Batter Milestones
- Parametric milestone profiles computed for **738** batters.
