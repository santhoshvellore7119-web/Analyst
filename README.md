# PitchIQ: Open-Source Professional Cricket Analytics Platform

Live match analysis, calibrated prediction models, 3D aerodynamic ball trajectory simulation, and on-demand DuckDB analytics on a zero-licence-cost stack.

[![PitchIQ CI](https://github.com/santhoshvellore7119-web/Analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/santhoshvellore7119-web/Analyst/actions)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)

---

## 1. Quickstart (Fresh Clone Setup)

> **Important:** Raw archives (`*.zip`), processed datasets (`*.parquet`), and the analytical database (`*.duckdb`) are excluded via `.gitignore`. After cloning, you must build the local dataset before starting historical analytics or running database-backed tests.

### Installation & Data Build
```bash
git clone https://github.com/santhoshvellore7119-web/Analyst.git
cd Analyst
pip install -e .

# 1. Download Cricsheet IPL JSON archive and build DuckDB + Parquet (requires internet access to cricsheet.org)
pitchiq build-data

# 2. Optional: Re-train the LightGBM model and regenerate reports/model cards
pitchiq train

# Or run the full end-to-end reproducibility & gate-enforcement pipeline in one command:
pitchiq reproduce
```

### Launch
Start the platform and web dashboard:
```bash
pitchiq
# or: python start_pitchiq.py
```
Or launch directly into the **Manual Live Match Scorer**:
```bash
pitchiq score
```
The web dashboard opens at [http://127.0.0.1:8000](http://127.0.0.1:8000).

*(In offline sandboxes where `cricsheet.org` is unreachable, `pitchiq test` skips DuckDB-dependent integration checks cleanly with an explicit skip message while running all unit, state-engine, API-fixture, and model tests.)*

---

## 2. Pluggable Real-Time Data Architecture & Operating Modes

PitchIQ separates live external feeds, manual scoring, historical replay, and simulated demos into four explicit operating modes:

1. **REAL_LIVE (`LIVE`)**: Connects to external cricket APIs (`GET /api/live/discover`, `POST /api/live/connect`):
   - **CricketData.org (CricAPI)**: Live match discovery (`currentMatches`), scorecards (`match_scorecard`), and ball-by-ball commentary (`match_bbb`) when `bbbEnabled: true`. Configure `CRICAPI_KEY=your_key` in `.env`. Free-tier keys expose scorecards only; PitchIQ updates aggregate score state honestly without inventing synthetic deliveries.
   - **RapidAPI Cricbuzz**: Live matches (`matches/v1/live`) and delivery commentary (`mcenter/v1/{id}/comm`). Configure `RAPIDAPI_KEY=your_key` in `.env`. Commentary text lacks radar speed, so `speed_kmh` is reported as `null` (`UNAVAILABLE`).
   - **Unconfigured / Disconnected Behavior**: Without API keys in `.env`, `/api/live/discover` returns `status: "UNCONFIGURED"` with an empty match list—never silently substituting fake live fixtures.
2. **MANUAL_LIVE (`MANUAL`)**: Interactive real-time scorer enforcing MCC Laws of Cricket (Laws 18, 21, 22: strike rotation on odd byes/leg-byes, no-ball combinations, run-outs, replacement batters). Requires zero external API keys.
3. **HISTORICAL_REPLAY (`REPLAY`)**: Replays genuine Cricsheet historical matches from DuckDB (`GET /api/replay/fixtures`) at variable speeds ($1\times, 2\times, 5\times$).
4. **SIMULATED_DEMO (`SIMULATED`)**: Static demonstration fixtures segregated under `GET /api/demo/fixtures` explicitly badged `SIMULATED`.

---

## 3. Machine Learning, Causal Priors & Honest Scope

PitchIQ trains and evaluates models with strict temporal partitioning and causal feature construction:
- **Zero-Leakage Causal Features (`22` inputs)**: Match context (`innings`, `over`, `ball`, `phase`, score, wickets, `balls_remaining`, `crr`, `target`, `runs_needed`, `rrr`), `batter_hand`, `bowler_type`, strictly causal **venue par score** (computed only from earlier completed matches), strictly causal **batter skill priors** (`sr`, `dot_pct`, `boundary_pct`, `out_pct`), and strictly causal **bowler skill priors** (`econ`, `dot_pct`, `boundary_pct`, `wkt_pct`) using Empirical Bayes shrinkage ($M=30$ balls). Categorical encoders are fit exclusively on `<= 2021` training rows.
- **Strict Time-Based Splits**:
  - Training: seasons $\le 2021$ (`208,042` deliveries)
  - Validation: seasons $2022–2023$ (`35,775` deliveries, early stopping only)
  - Holdout Test: seasons $\ge 2024$ (`51,915` deliveries)
- **Measured Holdout Benchmarks ($\ge 2024$ Seasons)**:
  - Multiclass Log Loss: **1.6345** vs. Baseline **1.6889** (**+3.22%**)
  - Wicket Brier Score: **0.04795** vs. Baseline **0.04823**
  - Dot Ball Brier Score: **0.18600** vs. Baseline **0.19501**
  - Boundary Brier Score: **0.16092** vs. Baseline **0.16602**
- **Format & Simulation Limitations (Important)**:
  - **IPL T20 Only ML Model**: The trained LightGBM booster (`ball_outcome_model.txt`) is trained exclusively on **IPL T20** deliveries. There are currently **no separate LightGBM models trained on ODI or Test ball-by-ball archives**.
  - **Test Match Simulator**: `simulate_test_match()` is a parametric multi-day geometric/normal Monte Carlo approximation (Win/Draw/Loss & projected totals), not a trained ball-by-ball ML model.
  - **"Who Will Score" / Top Scorer Panel**: `predict_top_scorer()` simulates independent Gamma run distributions parameterized by batting position and recent average/strike rate rather than running a coupled 11-batter ball-by-ball team innings simulation.
- **Native Model Format**: Saved as native LightGBM text (`ball_outcome_model.txt`) + JSON (`model_meta.json`, `player_priors.json`) without Python pickles. See [`reports/model_card.md`](reports/model_card.md).

---

## 4. Feature Provenance & Honest Labeling Matrix

| Module / Feature | Provenance Badge | Honest Implementation Reality |
|---|---|---|
| **Historical Match Archive** | `HISTORICAL` | 1,243 IPL matches and 295,732 deliveries (2008–2026) from Cricsheet Open Data (ODC-By). |
| **Live Match API Feeds** | `LIVE` | External REST APIs (CricketData.org, Cricbuzz RapidAPI) when `.env` keys are configured. |
| **Manual Live Scorer** | `MANUAL` | User-operated ball-by-ball scorer enforcing MCC Laws of Cricket. |
| **Historical Match Replay** | `REPLAY` | Genuine historical deliveries streamed sequentially from DuckDB. |
| **3D Ball Trajectory & LBW Physics Simulator** | `SIMULATED` | Deterministic aerodynamic ODE solver (`ball_tracking.py`) driven by manual slider or radar speed inputs. **PitchIQ has no video/camera computer-vision detection** and cannot measure real match deliveries from broadcast video. |
| **Monte Carlo Win Probability** | `SIMULATED` | 5,000 forward trajectories sampled from LightGBM outcome probabilities. |
| **Empirical Bayes Matchups** | `HISTORICAL / BAYES` | Head-to-head records shrunk toward hand/type cohort priors ($M=30$ balls). |
| **AI Cricket Analyst Copilot** | `AI-GENERATED` | Tactical briefs and commentary via local Ollama (`localhost:11434`) with rule-based fallback. |

---

## 5. CLI Commands & Testing

```bash
pitchiq build-data   # Download Cricsheet IPL JSON archive and build DuckDB + Parquet
pitchiq train        # Train causal LightGBM model and update reports/model card
pitchiq              # Start web dashboard (http://127.0.0.1:8000)
pitchiq score        # Open Manual Live Scorer
pitchiq adapt        # Run continuous model adaptation check
pitchiq test         # Run test suite (python -m unittest discover tests)
```

---

## 6. Data Attribution, Licensing & Legal Disclaimers

- **Data Attribution & License**: Match data is supplied courtesy of [Cricsheet](https://cricsheet.org/). Cricsheet distributes JSON, YAML, and CSV archives (used by `pitchiq build-data`) under the **Open Data Commons Attribution License (ODC-By)**, whereas Cricsheet's XML format is licensed under CC BY 4.0. See [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Trademark Notice**: "Hawk-Eye" is a registered trademark of Sony / Hawk-Eye Innovations Ltd. PitchIQ's 3D trajectory solver is an independent physics simulator with no video/camera tracking.
- **Non-Betting Disclaimer**: All forecasts and win probabilities are statistical estimates for analytical and educational use only.

## 7. License
PitchIQ is licensed under the [Apache License, Version 2.0](LICENSE).
