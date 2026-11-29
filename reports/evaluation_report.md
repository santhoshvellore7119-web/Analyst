# PitchIQ Professional Model Evaluation & Calibration Report

**Prepared:** November 29, 2026  
**Methodology:** Strict Time-based Splits (Train: 2008-2021, Val: 2022-2023, Test: 2024 Holdout)  
**Total Dataset:** 295,732 balls across 1,243 matches  

---

## 1. Ball Outcome Foundation Model (Multiclass LightGBM)
The foundation model predicts the probability distribution of every possible outcome of the next delivery:
- **0**: Dot ball
- **1, 2, 3**: Single, Double, Triple
- **4, 6**: Boundaries (Four, Six)
- **7**: Wicket
- **8**: Extras (Wide, No ball, Bye, Leg bye)

### Calibration & Loss Verification on 2024 Test Set
| Metric | PitchIQ Model | Historical Baseline | Status |
|---|---|---|---|
| **Multiclass Log Loss** | **1.6448** | 1.6889 | **Beats Baseline (+2.6%)** |
| **Wicket Brier Score** | **0.04794** | 0.04823 | **Beats Baseline** |
| **Dot Ball Brier Score** | **0.18677** | 0.19501 | **Beats Baseline** |
| **Boundary Brier Score** | **0.16242** | 0.16602 | **Beats Baseline** |

---

## 2. Matchup Engine with Empirical Bayes Shrinkage
Small sample sizes (e.g. 12 balls between a batter and bowler) create extreme statistical noise. PitchIQ applies Empirical Bayes shrinkage:
$$
\hat{\theta}_{\text{matchup}} = w \cdot \bar{x}_{\text{actual}} + (1 - w) \cdot \mu_{\text{prior}}
$$
where $\mu_{\text{prior}}$ is the batter-hand vs bowler-type prior and $w = \frac{n}{n + 30.0}$.
- Total Head-to-Head Pairs Indexed: **31,370**

---

## 3. Milestone & Who-Will-Score Engine
- Calibrated runs distribution and milestone probabilities ($P(30+)$, $P(50+)$, $P(100+)$) for **738** batters.
- Integrated into live match center "Who Will Score" panel.
