# PitchIQ: Free Professional Cricket Analytics Platform

Live analysis, on-demand data, trained prediction models, and Hawk-Eye-style ball tracking, built on a zero-licence-cost stack adhering to the **PitchIQ Master Plan**.

---

## 1. System Architecture & Zero-Licence Stack

- **Data Store & Analytics Engine**: In-memory **DuckDB** + column-oriented **Parquet** files indexing 295,732 deliveries across 1,243 historical IPL matches (2008–2024) from Cricsheet Open Data.
- **Machine Learning**: **LightGBM** multiclass ball-outcome classification, isotonic calibration, and empirical Bayes shrinkage.
- **Simulation**: Vectorized **Monte Carlo engine** running 5,000–10,000 forward simulations per ball in < 50ms.
- **Tracking Physics**: **PitchIQ Tracking** 3D aerodynamic trajectory solver with Magnus swing/drift, seam/spin pitch collision, restitution, and official Hawkeye LBW adjudication with Umpire's Call margins.
- **Field Optimization**: Real geometry 2D ground model with 30-yard inner circle, boundary detection, legal restriction checks (Powerplay max 2 outside, Bodyline leg-side checks), and gap vulnerability heatmap.
- **Query & NLP Engine**: Natural Language to SQL converter executing safe read-only queries on DuckDB.
- **Backend**: **FastAPI** + **Uvicorn** REST & WebSocket server.
- **Frontend**: Responsive Single-Page Application (SPA) with dark-mode sports design, HTML5 Canvas 3D pitch view, and interactive charts.

---

## 2. Models & Calibration Verification

PitchIQ strictly follows the Master Plan training principles:
1. **Time-Based Splits Only**: Training on seasons $\le 2021$ (208,042 deliveries), Validation on 2022–2023 (35,775 deliveries), and Holdout Testing on the **2024 Season** (51,915 deliveries). No future leakage.
2. **Probability Calibration**: Calibrated against empirical baselines.
3. **Evaluation on 2024 Holdout Test Set**:

| Model Metric | PitchIQ Model | Historical Baseline | Quality Bar Status |
|---|---|---|---|
| **Multiclass Log Loss** | **1.6448** | 1.6889 | **Beats Baseline (+2.6% improvement)** |
| **Wicket Brier Score** | **0.04794** | 0.04823 | **Beats Baseline** |
| **Dot Ball Brier Score** | **0.18677** | 0.19501 | **Beats Baseline** |
| **Boundary Brier Score** | **0.16242** | 0.16602 | **Beats Baseline** |

### Empirical Bayes Matchup Shrinkage
To eliminate small-sample noise (e.g. 10 balls between batter and bowler), PitchIQ applies empirical Bayes shrinkage:
$$
\hat{\theta} = w \cdot \bar{x}_{\text{actual}} + (1 - w) \cdot \mu_{\text{prior}}
$$
where sample weight $w = \frac{n}{n + 30}$. Over 25,000 head-to-head pairs are indexed.

---

## 3. Quick Start & Execution

### 1-Click Launch
Double-click `run_pitchiq.bat` or run:
```bash
python start_pitchiq.py
```
This automatically boots the FastAPI backend and opens the PitchIQ web app at:
- **Web Interface**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive API Docs (Swagger)**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Running Automated Test Suite
To execute the QA suite across data integrity, model inference, Monte Carlo simulation, 3D tracking physics, field rules, and REST endpoints:
```bash
python -m unittest pitchiq/tests/test_pitchiq.py
```

---

## 4. Platform Features

1. **Live Match Centre**:
   - Real-time scorecard, CRR, Target, and RRR.
   - 10,000-sim Monte Carlo Win Probability dynamic curve.
   - Projected score bands (median $p50$, $80\%$ confidence range $p10 - p90$).
   - Match Pressure Index gauge ($0 - 100$).
   - Next-ball outcome probabilities (Dot, 1, 2, 4, 6, Wicket, Extra).
2. **PitchIQ 3D Ball Tracking & LBW Predictor**:
   - Full 3D trajectory visualization on cricket pitch with perspective projection.
   - Interactive speed ($80-155$ km/h), pitch length, swing acceleration, and spin turn sliders.
   - Official Hawk-Eye style LBW decision protocol: Pitching (In Line / Outside Off / Outside Leg), Impact, and Wickets Hitting with Umpire's Call margins.
3. **Field Setting Analyzer & Optimizer**:
   - 2D cricket ground with 30-yard circle and 70m boundary rope.
   - Automated rules engine validating Powerplay limits and anti-Bodyline leg-side limits.
   - Boundary gap detection highlighting vulnerable scoring angles.
   - 3 tactical presets: Run Containment, Attacking Wicket Trap, and Death Overs Protection.
4. **Matchup Engine**:
   - Direct head-to-head lookup between any batter and bowler.
   - Shows raw stats vs Bayes shrunk strike rate and dismissal risk.
5. **Natural Language to DuckDB SQL Query**:
   - Translates English questions into validated read-only SQL queries.
   - Instant sortable data table and CSV download.

---

## 5. Legal & Data Attribution

- Data source: **Cricsheet** open data format ([cricsheet.org](https://cricsheet.org)) used under Creative Commons attribution terms.
- Disclaimers: Hawk-Eye is a trademark of Sony. PitchIQ Tracking is an independent physical simulation approximation.
