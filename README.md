# PitchIQ: Open-Source Professional Cricket Analytics Platform

Live match analysis, calibrated prediction models, 3D ball trajectory simulation, and on-demand analytics on a zero-licence-cost stack.

[![PitchIQ CI](https://github.com/santhoshvellore7119-web/Analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/santhoshvellore7119-web/Analyst/actions)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)

---

## 1. Quickstart (Under 5 Minutes)

### Installation
Clone the repository and install in editable mode:
```bash
git clone https://github.com/santhoshvellore7119-web/Analyst.git
cd Analyst
pip install -e .
```

### Launch
Start the platform and web dashboard:
```bash
pitchiq
```
Or launch directly into the **Manual Live Match Scorer**:
```bash
pitchiq score
```
The web dashboard opens automatically at [http://127.0.0.1:8000](http://127.0.0.1:8000).

---

## 2. Pluggable Real-Time Data Architecture & Operating Modes

PitchIQ features four explicit, honest operating modes with transparent provenance badges:

1. **REAL_LIVE (`LIVE`)**: Genuine live API connection to external cricket data providers:
   - **CricketData.org (CricAPI)**: Live match discovery (`currentMatches`), scorecards, and ball-by-ball commentary (`match_bbb`) when `bbbEnabled: true`. Configure `CRICAPI_KEY=your_key` in `.env`. Note: Free-tier accounts on CricAPI provide scorecard updates without ball telemetry; PitchIQ updates scorecard state honestly without fabricating synthetic balls.
   - **RapidAPI Cricbuzz**: Active international and domestic fixtures with delivery-by-delivery commentary (`mcenter/v1/{id}/comm`). Configure `RAPIDAPI_KEY=your_key` in `.env`.
   - **Sportmonks**: Official cricket API live scores. Configure `SPORTMONKS_TOKEN=your_token` in `.env`.
2. **MANUAL_LIVE (`MANUAL`)**: Interactive real-time scorer allowing an analyst or user to score any in-progress match ball-by-ball with strict MCC Laws of Cricket enforcement (Laws 18, 21, 22: strike rotation on odd byes/leg-byes, no-ball combinations, run-outs, and new batter entry). Zero external API dependencies required.
3. **HISTORICAL_REPLAY (`REPLAY`)**: High-fidelity replay of 1,243 historical matches from DuckDB at variable speeds ($1\times, 2\times, 5\times$) for strategy backtesting and demonstration.
4. **SIMULATED_DEMO (`SIMULATED`)**: Synthesized demo match explicitly labeled as simulated. When an external connection drops, PitchIQ surfaces an explicit error rather than silently fabricating random walk data.

---

## 3. Machine Learning & Calibration

PitchIQ is built with scientific rigor and transparent evaluations:
- **Strict Time-Based Splits**: Training on seasons $\le 2021$ ($208,042$ deliveries), validation on $2022–2023$ ($35,775$ deliveries), and holdout testing on the **2024 season** ($51,915$ deliveries). Zero future-leakage.
- **Native Model Format**: Models are saved in native LightGBM text format (`ball_outcome_model.txt`) with metadata (`model_meta.json`) instead of unsafe Python pickles.
- **Holdout Benchmarks (2024 Season)**:
  - Multiclass Log Loss: **1.6448** vs. Baseline **1.6889** (+2.6% improvement)
  - Wicket Brier Score: **0.04794** vs. Baseline **0.04823**
  - Dot Ball Brier Score: **0.18677** vs. Baseline **0.19501**
  - Boundary Brier Score: **0.16242** vs. Baseline **0.16602**
- **Empirical Bayes Matchup Shrinkage**: Eliminates small-sample variance across $25,000+$ batter vs. bowler matchups using prior weighting $w = \frac{n}{n + 30}$.

Full model card and reproducible training parameters are available in [`reports/model_card.md`](reports/model_card.md).

---

## 4. Feature Provenance & Honest Labeling Matrix

PitchIQ adheres to strict scientific honesty. Every feature, visualization, and metric is labeled with clear provenance:

| Module / Feature | Provenance Badge | Description |
|---|---|---|
| **Historical Match Archive** | `HISTORICAL` | 1,243 genuine matches and 295,732 deliveries from Cricsheet Open Data. |
| **Live Match API Feeds** | `LIVE` | Real-time external REST APIs (CricketData.org, Sportmonks, Cricbuzz RapidAPI). |
| **Manual Live Scorer** | `LIVE` | Interactive live match scorer enforcing MCC Laws of Cricket. |
| **Historical Match Replay** | `REPLAY` | Historical deliveries streamed sequentially with speed pacing. |
| **Hawk-Eye-style LBW Simulation** | `SIMULATED` | Pure physics-based trajectory solver; **never** claims proprietary camera-based tracking. |
| **Monte Carlo Win Probability** | `SIMULATED` | 5,000 forward game trajectories simulated per delivery. |
| **Wagon Wheel & Pitch Map** | `SIMULATED / GEOMETRIC` | 360° ground angle & pitch bounce derived from ball telemetry. |
| **Empirical Bayes Matchups** | `HISTORICAL / BAYES` | Head-to-head records shrunk towards league-wide priors ($C=30$ balls). |
| **AI Cricket Analyst Copilot** | `AI-GENERATED` | Broadcast commentary and tactical briefs synthesized via local Ollama models. |

---

## 5. Platform Modules

- **Broadcast Telemetry Studio & Match Centre**: Real-time broadcast ribbon with in-play scores, CRR/RRR, target metrics, live dual-team gradient win probability bar, 5,000-run Monte Carlo simulation, pressure meters ($0-100$), recent ball chips, and next-ball outcome distributions.
- **Center Visual Analytics Hub**: Multi-mode visual telemetry switcher toggling instantly between **Over-by-Over Worm Chart**, **Top-Down Pitch Map & Landing Zones**, **8-Sector Radial Wagon Wheel**, and **11-Fielder Tactical Field Gaps**.
- **AI Cricket Analyst Copilot**: Powered by local Ollama (`llama3.2` / `qwen2.5` / Claude Code companion) with analytical fallback, generating automated live TV ball-by-ball commentary, real-time tactical advice, death overs strategy, and conversational cricket Q&A with zero API token costs.
- **Live Match Discovery Radar**: Real-time scanner identifying active fixtures worldwide across Test, ODI, and T20 formats with live speeds and 1-click live pipeline streaming.
- **Multi-Format Historical Match Research Lab**: Archive of 1,243 matches searchable across all formats (IPL, T20I, ODI, Test), seasons, teams, and venues, complete with full ball-by-ball scorecards, wagon wheels, and phase comparison analytics.
- **Autonomous Continuous Learning Pipeline**: Continuous model retraining engine (`pitchiq adapt`) incrementally expanding trees, evaluating log-loss drift, and maintaining an immutable adaptation ledger.
- **Hawk-Eye-style LBW Simulation**: 3D aerodynamic physics model (gravity, drag, Magnus swing, pitch bounce, and spin turn) with simulated LBW adjudication protocol and *Umpire's Call* margins.
- **Field Setting Analyzer & Optimizer**: 2D ground model with ICC 30-yard circle rule validation, anti-bodyline leg-side checks, and boundary gap detection.
- **Natural Language to DuckDB SQL**: Converts English cricket queries into safe, parameterized, read-only SQL queries over $295,000+$ deliveries.

---

## 6. CLI Commands

```bash
pitchiq              # Start server and open dashboard
pitchiq score        # Open Manual Live Scorer
pitchiq adapt        # Run autonomous continuous model adaptation
pitchiq build-data   # Download and rebuild Cricsheet DuckDB database
pitchiq train        # Train LightGBM model and update model card
pitchiq test         # Run unit, integration, and AI copilot tests
```

---

## 6. Testing

Run all unit, safety, and integration tests:
```bash
pitchiq test
# or
python -m unittest discover tests
```

---

## 7. Data Attribution & Legal Disclaimers

- **Data Attribution**: Match data is provided courtesy of [Cricsheet](https://cricsheet.org/) under the Creative Commons Attribution 4.0 International (CC BY 4.0) license. See [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Trademark Notice**: "Hawk-Eye" is a registered trademark of Sony / Hawk-Eye Innovations Ltd. PitchIQ's ball trajectory simulation is an independent approximation. "IPL" and team names are used purely descriptively.
- **Non-Betting Disclaimer**: All projections and win probabilities are probabilistic statistical estimates for educational and analytical research. PitchIQ is not a betting tool.

---

## 8. License

PitchIQ is licensed under the [Apache License, Version 2.0](LICENSE).
