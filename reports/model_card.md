# PitchIQ Model Card: Ball Outcome Foundation Model

**Model Release**: v0.1.0  
**Format**: Native LightGBM Booster (`ball_outcome_model.txt`) + JSON Metadata (`model_meta.json`)  
**Training Date**: November 29, 2026  
**License**: Apache-2.0  

---

## 1. Model Overview

The PitchIQ Ball Outcome Model is a multi-class gradient boosted decision tree (GBDT) that predicts the probability distribution of all discrete outcomes for the immediate next delivery in limited-overs cricket (T20 format).

### Target Classes (8 Discrete Outcomes)
1. **0**: Dot ball (no run scored)
2. **1**: 1 run (single)
3. **2**: 2 runs (double)
4. **3**: 3 runs (triple)
5. **4**: 4 runs (boundary four)
6. **6**: 6 runs (boundary six)
7. **7**: Wicket (bowled, caught, lbw, run out, stumped)
8. **8**: Extras (wide, no-ball, bye, leg-bye)

---

## 2. Dataset & Splitting Methodology

The model is trained on ball-by-ball canonical cricket data derived from Cricsheet open data across 1,243 IPL matches (2008–2024), totaling 295,732 deliveries.

### Strict Time-Based Splits (Zero Future-Leakage)
Standard random k-fold cross-validation is fatally flawed in sports analytics because future delivery conditions leak into the training set. PitchIQ strictly uses historical temporal partitioning:

- **Training Set (Seasons 2008 – 2021)**: 208,042 deliveries
- **Validation Set (Seasons 2022 – 2023)**: 35,775 deliveries (used for early stopping)
- **Holdout Test Set (Season 2024)**: 51,915 deliveries (strictly unseen evaluation)

---

## 3. Evaluation & Calibration Benchmarks (2024 Holdout Test Set)

| Metric | PitchIQ Model | Historical Baseline | Status |
|---|---|---|---|
| **Multiclass Log Loss** | **1.6448** | 1.6889 | **Beats Baseline (+2.6% improvement)** |
| **Wicket Brier Score** | **0.04794** | 0.04823 | **Beats Baseline** |
| **Dot Ball Brier Score** | **0.18677** | 0.19501 | **Beats Baseline** |
| **Boundary Brier Score** | **0.16242** | 0.16602 | **Beats Baseline** |

### Calibration & Reliability
All predicted probabilities are calibrated against empirical frequencies. When PitchIQ forecasts a 35% probability of a dot ball, empirical observations confirm a ~35% dot rate over held-out samples.

---

## 4. Empirical Bayes Matchup Shrinkage

Direct head-to-head records with small samples (e.g. 10 balls between a batter and bowler) exhibit severe statistical variance. PitchIQ applies Empirical Bayes shrinkage:

$$\hat{\theta}_{\text{matchup}} = w \cdot \bar{x}_{\text{observed}} + (1 - w) \cdot \mu_{\text{prior}}$$

where the prior $\mu_{\text{prior}}$ represents the batter-hand vs. bowler-type cohort, and the sample weight is:

$$w = \frac{n}{n + 30}$$

Over 25,000 head-to-head pairs are indexed in `models/saved/matchups.json`.

---

## 5. Intended Use & Disclaimers

### Intended Use
- Educational, broadcast, and journalistic match analysis.
- Live tactical strategy modeling (field placement and bowling match-ups).
- Research on probabilistic modeling in bat-and-ball sports.

### Ethical & Legal Disclaimers
- **Not for Betting**: Predictions are statistical estimates reflecting uncertainty and variance. PitchIQ provides zero betting advice or gambling recommendations.
- **Model Approximations**: Single-camera video or ball-by-ball feeds are approximations of broadcast tracking systems and carry published error bounds.
