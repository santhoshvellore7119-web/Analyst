# PitchIQ Model Evaluation & Calibration Report

**Prepared:** 2026-12-01 | **Git Commit:** `4d91314` | **Seed:** `42`  
**Data Version:** `cricsheet-ipl-2008-2026-sha256:b332750278aa` (`2008-04-18` to `2026-05-31`)  
**Methodology:** Strict Time-based Splits (Train: <=2021 [208,042 balls], Val: 2022-2023 [35,775 balls], Holdout Test: >=2024 [51,915 balls])  
**Leakage Prevention:** Strictly causal pre-match `venue_par`, `batter_prior_*`, and `bowler_prior_*` features (prior matches only); categorical encoders fit solely on training rows.  
**Dataset Scope:** Cricsheet IPL Open Data (2008-2026: 295,732 deliveries across 1,243 matches)

---

## 1. Ball Outcome Foundation Model & Release Gates (`all_passed=True`)
| Metric | PitchIQ Model | Empirical Train Baseline | Status |
|---|---|---|---|
| **Multiclass Log Loss** | **1.6345** | 1.6889 | **Beats Baseline (+3.22%, 95% CI -0.05774..-0.05145)** |
| **Mean ECE (%)** | **1.48%** | < 2.00% gate | **PASS** |
| **Max Slice ECE (%)** | **2.45%** | < 4.00% gate | **PASS** |
| **Wicket Brier Score** | **0.04795** | 0.04823 | **Beats Baseline** |
| **Dot Ball Brier Score** | **0.18600** | 0.19501 | **Beats Baseline** |
| **Boundary Brier Score** | **0.16092** | 0.16602 | **Beats Baseline** |
| **State-Only Ablation Log Loss** | **1.6345** | 1.6455 (13 state features) | **Skill Priors Lift CI -0.01269..-0.00934** |

---

## 2. Matchup Engine with Empirical Bayes Shrinkage
- Head-to-head lookup pairs indexed: **31,370** (shrinkage weight $M=30$ balls).

## 3. Historical Batter Milestones
- Parametric milestone profiles computed for **738** batters.
