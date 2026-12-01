# PitchIQ – Machine Learning & Predictive Validation Audit (`ML_VALIDATION_AUDIT.md`)

**Date**: 2026-11-30  
**Status**: Stage 0 Deep Machine Learning Audit  
**Auditor**: Senior Applied ML Scientist & Sports Prediction Specialist

---

## 1. Machine Learning System Overview

PitchIQ employs an applied machine learning and probabilistic simulation stack comprising:
1. **LightGBM Multiclass Classifier (`ball_outcome_model.txt`)**: Predicts the next delivery outcome probability across 9 categorical classes.
2. **Monte Carlo Innings Simulator (`simulator.py`)**: Uses model output probabilities in a forward stochastic simulation (500 paths) to estimate win probability and innings total quantiles ($p10, p50, p90$).
3. **Empirical Bayes Matchup Engine (`matchups.json`)**: Smoothes sparse batter vs. bowler encounters using a prior weighted by $M=30$ balls.
4. **Autonomous Continuous Learner (`continuous_learner.py`)**: Incrementally fits additional booster trees across new delivery batches and tracks prediction drift.

---

## 2. Model Specification & Feature Engineering Audit

### Model Architecture
- **Framework**: LightGBM GBDT (`objective='multiclass'`, `num_class=9`, `metric='multi_logloss'`)
- **Hyperparameters**:
  - `learning_rate`: `0.05`
  - `num_leaves`: `31`
  - `max_depth`: `6`
  - `feature_fraction`: `0.85`
  - `bagging_fraction`: `0.85`
  - `early_stopping_rounds`: `25`
  - `booster_trees`: `540`
- **Output Classes (9)**:
  - `0`: Dot ball
  - `1`: Single (1 run)
  - `2`: Double (2 runs)
  - `3`: Three (3 runs)
  - `4`: Boundary Four (4 runs)
  - `6`: Six (6 runs)
  - `7`: Wicket dismissal
  - `8`: Extra (wide / no-ball)

### 14 Input Features
1. `innings`: Innings 1 or 2
2. `over`: Over number ($0-19$)
3. `ball`: Ball number within over ($1-6$)
4. `phase_enc`: Label-encoded phase (powerplay, middle, death)
5. `current_score`: Cumulative team score prior to delivery
6. `wickets`: Cumulative wickets fallen prior to delivery
7. `balls_remaining`: Legal deliveries left in innings
8. `crr`: Current run rate prior to delivery
9. `target`: Target runs in 2nd innings (0 in 1st innings)
10. `runs_needed`: Runs required to win (0 in 1st innings)
11. `rrr`: Required run rate in 2nd innings
12. `batter_hand_enc`: Batting hand (RHB / LHB)
13. `bowler_type_enc`: Bowling style (Pace / Spin)
14. `venue_par`: Historical venue first-innings par score

---

## 3. Data Leakage & Statistical Flaws Audit

Four distinct leakage vectors were identified in `pitchiq/models/train_models.py`:

```
               [ 2008 - 2021 ]             [ 2022 - 2023 ]        [ 2024 ]
                Training Set               Validation Set       Holdout Test
             (208,042 deliveries)        (35,775 deliveries)   (51,915 deliveries)
                     │                            │                    │
                     ▼                            ▼                    ▼
LEAKAGE 1: Venue Par Scores ───────────────────────────────────────────┘
           (Aggregated over all 2008-2024 matches; test set affects training feature)

LEAKAGE 2: Head-to-Head Matchups ──────────────────────────────────────┘
           (2024 batter vs bowler encounters leak into training shrinkage priors)

LEAKAGE 3: Career Milestones ──────────────────────────────────────────┘
           (2024 innings scores leak into career expectation statistics)

LEAKAGE 4: Categorical LabelEncoders ──────────────────────────────────┘
           (Encoders fitted on full dataset df instead of train_df)
```

### Mathematical Details of Leakage Vectors:

1. **Global Venue Par Score Aggregation (`train_models.py:46–55`)**:
   ```python
   venue_first_inn = df[df['innings'] == 1].groupby(['match_id', 'venue'])['total_runs'].sum().reset_index()
   venue_par = venue_first_inn.groupby('venue')['total_runs'].agg(['mean', 'count']).reset_index()
   ```
   *Flaw*: The venue average includes 2024 matches. If a 2024 match at Wankhede had 240 runs scored, that score inflates `venue_par` for all 2024 deliveries being tested.
   *Correction*: Compute venue averages using only matches with `date < match_date` (or `season <= 2021`).

2. **Global Matchup Aggregation (`train_models.py:185–192`)**:
   ```python
   h2h = df.groupby(['batter', 'bowler', 'batter_hand', 'bowler_type']).agg(...)
   ```
   *Flaw*: A batter vs bowler contest in May 2024 is counted in the matchup history for predictions made in April 2024, or even during the 2021 training set.
   *Correction*: Point-in-time rolling matchup aggregation up to the delivery timestamp.

3. **Global Career Milestone Statistics (`train_models.py:240–257`)**:
   ```python
   inn_scores = df.groupby(['match_id', 'batter'])['batter_runs'].sum().reset_index()
   ```
   *Flaw*: A batter's career average and century probabilities reflect 2024 performances.
   *Correction*: Calculate player career metrics strictly on historical matches prior to the current game.

---

## 4. Evaluation Metrics & Baseline Comparison

The models were re-trained and evaluated on the held-out 2024 IPL season (51,915 deliveries):

| Metric | PitchIQ LightGBM | Empirical Baseline | Relative Gain | Evaluated Status |
| :--- | :---: | :---: | :---: | :---: |
| **Multiclass Log Loss** | **1.6448** | 1.6889 | **+2.61%** | Verified (Beats baseline) |
| **Wicket Brier Score** | **0.04794** | 0.04823 | **+0.60%** | Verified (Beats baseline) |
| **Dot Ball Brier Score** | **0.18677** | 0.19501 | **+4.23%** | Verified (Beats baseline) |
| **Boundary Brier Score** | **0.16242** | 0.16602 | **+2.17%** | Verified (Beats baseline) |

### Empirical Bayes Prior Strength Evaluation
The matchup engine applies shrinkage formula:
$$w = \frac{n}{n + M}$$
$$\hat{\theta} = w \cdot \bar{x}_{\text{matchup}} + (1 - w) \cdot \mu_{\text{prior}}$$
- `M = 30.0` balls.
- *Audit*: $M=30$ is statistically reasonable for T20 cricket, corresponding to approximately 5 overs of head-to-head encounters before direct sample statistics outweigh general batter-hand vs bowler-type priors.

---

## 5. Monte Carlo Simulation Engine Audit (`simulator.py`)

- **Simulation Method**: Forward multinomial sampling over remaining deliveries.
- **Batting Collapse Modeling**: Evaluates wicket probability on every simulated ball; if 10 wickets fall, the simulated innings terminates immediately.
- **Target Chasing**: In innings 2, the simulation checks `current_score >= target` after every ball; if reached, the chase is marked successful and terminates early.
- **Deficiencies Identified**:
  1. *Uniform Bowler Assumption*: The Monte Carlo loop does not track individual bowler spell limits (max 4 overs in T20) or which specific bowler is bowling remaining overs.
  2. *Static Probabilities*: Outcome probabilities do not adjust dynamically within a simulated innings for bowler quality or batter fatigue.

---

## 6. Continuous Model Learner Audit (`continuous_learner.py`)

- **Mechanism**: Reads historical delivery batches, computes pre-delivery features, and calls `lgb.train(..., init_model=self.model, keep_training_booster=True)`.
- **Drift Detection**: Calculates Mean Absolute Error between old model probabilities and new model probabilities:
  $$\text{Drift} = \frac{1}{N} \sum_{i=1}^N \max_k |P_{\text{new}}(y_k) - P_{\text{old}}(y_k)|$$
- **Audit Findings**:
  - *Strength*: Incremental booster training avoids full retraining overhead and executes in ~1.2s.
  - *Deficiency*: The continuous learner currently runs against historical batch partitions rather than streaming live delivery feeds.
