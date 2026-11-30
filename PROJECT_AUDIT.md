# PitchIQ – Stage 0 Complete Project Audit (`PROJECT_AUDIT.md`)

**Date of Audit**: 2026-11-30  
**Repository**: [Analyst / PitchIQ](https://github.com/santhoshvellore7119-web/Analyst)  
**Auditor**: Senior Software Architect, Cricket Data Engineer, ML Engineer & Product Security Auditor  
**Audit Scope**: Complete repository inspection, execution flow tracing, data authenticity verification, and feature categorization.

---

## 1. Executive Summary & Repository Status

PitchIQ was originally developed as a portfolio cricket analytics platform with a DuckDB + Parquet data store, a LightGBM multi-class model, Monte Carlo simulation, FastAPI backend, and a single-page broadcast web dashboard.

This Stage 0 audit determines the exact state of every component, categorizing them into:
1. **Fully Implemented and Tested**
2. **Implemented but Untested**
3. **Partially Implemented**
4. **Mocked or Simulated**
5. **Not Implemented**

### Feature Reality Scorecard

| Component / Subsystem | Implementation Reality | Functional Status | Data Source |
| :--- | :--- | :--- | :--- |
| **Historical Match Data & Ingestion** | Partially Implemented | Working for IPL only | Genuine Cricsheet ball-by-ball JSON |
| **DuckDB Database & Schemas** | Fully Implemented & Tested | Working (1,243 matches, 295,732 balls) | Genuine Cricsheet Parquet exports |
| **Historical Research Lab & Dossiers** | Fully Implemented & Tested | Working (scorecards, worms, phases) | Genuine historical delivery aggregates |
| **Natural Language to DuckDB SQL** | Fully Implemented & Tested | Working (parameterized, read-only) | Genuine DuckDB SQL execution |
| **Historical Match Replay Engine** | Fully Implemented & Tested | Working (1x, 2x, 5x pacing) | Genuine historical delivery stream |
| **Manual Live Scorer Adapter** | Fully Implemented & Tested | Working (ball arithmetic, state machine) | Real human / analyst ball input |
| **Monte Carlo Simulator (Win Prob/Bands)**| Fully Implemented & Tested | Working (vectorized numpy, 500 sims) | LightGBM inference + situational state |
| **LightGBM Ball Outcome Model** | Fully Implemented & Tested | Working (14 features, log loss 1.6448) | Cricsheet IPL historical deliveries |
| **Matchup Engine (Empirical Bayes)** | Fully Implemented & Tested | Working ($M=30$ prior shrinkage) | Cricsheet batter vs bowler stats |
| **AI Cricket Analyst Copilot** | Fully Implemented & Tested | Working (Ollama `qwen3.5:4b` + fallback) | Situation state + LLM prompt generation |
| **Continuous Learning Engine** | Partially Implemented | Working on historical slices | Re-training on historical delivery batches |
| **HTTP Poll Live Adapter** | Partially Implemented | Stub only (no parsing logic) | None (mock poll loop) |
| **Live Match Discovery Radar** | Mocked / Simulated | Synthetic fixtures + random walk | Hardcoded dictionaries + random generator |
| **3D Ball Trajectory Simulator** | Mocked / Simulated | Numerical physics simulation | Differential equations ($F_{drag}, g, \text{Magnus}$) |
| **Wagon Wheel & Pitch Map (Live View)**| Mocked / Simulated | Hardcoded canvas vectors | Static coordinates array in JavaScript |
| **Field Setting Gap Optimizer** | Partially Implemented | Rule validator + angle heuristic | ICC rule limits + synthetic angular gaps |
| **Multi-Format Support (Test, ODI)** | Not Implemented | Database contains only IPL/T20 matches | T20 only in DuckDB; zero Test/ODI data |
| **Real External Cricket API Feeds** | Not Implemented | No live external API integration | None |

---

## 2. Granular Module-by-Module Audit

### 2.1. `pitchiq/engine/adapters.py`
- **Class `FeedAdapter`**: Abstract base class defining `connect()`, `stream()`, `close()`. Clean abstraction.
- **Class `ReplayAdapter`**:
  - *Reality*: Fully implemented and tested. Queries DuckDB for match deliveries, yields `CanonicalDelivery` objects with asyncio sleep pacing.
  - *Data authenticity*: Genuine Cricsheet deliveries.
- **Class `ManualScorerAdapter`**:
  - *Reality*: Fully implemented and tested. Maintains live match state (current score, wickets, over, ball, extras, legal balls, CRR, RRR), validates legal deliveries, and queues events for WebSocket broadcast.
  - *Data authenticity*: Genuine user input.
- **Class `HttpPollAdapter`**:
  - *Reality*: Partially implemented (Stub).
  - *Flaw*: Lines 268–272 poll an HTTP URL but do not parse response data or yield `CanonicalDelivery` instances. Contains placeholder comments.

### 2.2. `pitchiq/engine/live_discovery.py`
- **Class `LiveMatchScanner`**:
  - *Reality*: Mocked / Simulated.
  - *Flaw*: Uses hardcoded fixtures (`LIVE_INT_TEST_01`, `LIVE_T20_IPL_02`, `LIVE_ODI_CWC_03`, `LIVE_T20_BBL_04`). In `scan_active_matches()`, balls advance automatically with `runs = random.choice([0, 1, 2, 4, 6])` and speeds randomly sampled from `uniform(132.0, 148.5)`.
  - *Impact*: Misrepresents simulated random data as live international matches.

### 2.3. Historical Data Ingestion (`pitchiq/data/pipeline.py`)
- **Functions `extract_cricsheet_data()` & `download_cricsheet_data()`**:
  - *Reality*: Fully functional for IPL data only.
  - *Strengths*: Auto-downloads Cricsheet zip, normalizes player names, extracts 295,732 deliveries across 1,243 matches, computes situational game state prior to each delivery, exports Parquet tables, and creates DuckDB database with analytical views.
  - *Limitations*: Ingests only IPL T20 matches (`ipl_json.zip`). Does not ingest international T20, ODI, or Test matches.

### 2.4. DuckDB Database (`pitchiq/data/pitchiq.duckdb`)
- **Tables & Views**:
  - `matches` (1,243 rows): `match_id`, `season`, `date`, `venue`, `city`, `team1`, `team2`, `toss_winner`, `toss_decision`, `winner`, `player_of_match`, `target_score`, `match_format`.
  - `deliveries` (295,732 rows): 30 columns capturing pre-delivery game state, situational pressure, batter/bowler names and styles, and outcome class ($0-8$).
  - `player_batting_summary`: Analytical view aggregating career runs, balls, strike rate, average, boundaries.
  - `player_bowling_summary`: Analytical view aggregating career overs, runs conceded, wickets, economy, bowling average.
  - *Integrity*: Fully verified. DuckDB runs strictly in read-only mode for user queries.

### 2.5. Match State Engine (`pitchiq/engine/live_feed.py` & `adapters.py`)
- **`LiveFeedManager`**:
  - *Reality*: Operational for Replay and Manual Scorer.
  - *Execution*: On delivery arrival, pushes features through LightGBM for outcome probabilities, runs Monte Carlo simulation (500 iterations), calculates trajectory, invokes AI Copilot, logs latency ($p50, p95$), and broadcasts JSON to WebSocket subscribers.
  - *Limitation*: State engine assumes a 20-over limit (`balls_remaining = max(0, 120 - legal_balls)`) and does not natively support 50-over (ODI) or multi-day unlimited over (Test) dynamics.

### 2.6. Visual Telemetry (Worm, Pitch Map, Wagon Wheel, Field Gaps)
- **Over-by-Over Worm**:
  - *Historical Lab*: Genuine. Computed by querying `MAX(current_score)` grouped by over from DuckDB.
  - *Live Match Studio*: Fully functional live win probability curve and run progression.
- **Top-Down Pitch Map & Landing Zones**:
  - *Reality*: Simulated.
  - *Flaw*: Cricsheet data has no ball pitching coordinates. Pitch landing spots shown on the live canvas are synthetically rendered sample points.
- **8-Sector Radial Wagon Wheel**:
  - *Reality*: Simulated.
  - *Flaw*: Cricsheet JSON data does not record 2D shot trajectories or boundary angles. The live wagon wheel renders illustrative vectors rather than real optical coordinates.
- **Field Setting Optimizer (`field_optimizer.py`)**:
  - *Reality*: Rule validator is real; gap detector is heuristic.
  - *Strengths*: Accurately validates ICC rules (max 2 outside 30 yards in powerplay, max 5 in non-powerplay, max 5 leg-side, max 2 behind square leg).
  - *Limitation*: Detects gaps using angular differences between boundary fielders without real tracking coordinates.

### 2.7. Machine Learning & Monte Carlo Simulation (`train_models.py`, `simulator.py`)
- **Model Architecture**: LightGBM Multi-class GBDT (9 classes: dot, 1, 2, 3, 4, 6, wicket, extra).
- **Features (14)**: `innings`, `over`, `ball`, `phase_enc`, `current_score`, `wickets`, `balls_remaining`, `crr`, `target`, `runs_needed`, `rrr`, `batter_hand_enc`, `bowler_type_enc`, `venue_par`.
- **Performance**: Test Log Loss: `1.6448` vs Baseline `1.6889` (+2.6% gain).
- **Audit Finding**: Data leakage detected in global calculation of `venue_par`, `matchups.json`, `milestones.json`, and `LabelEncoder`.

### 2.8. AI Cricket Analyst Copilot (`pitchiq/engine/ai_copilot.py`)
- **Integration**: Local Ollama instance (`http://localhost:11434`, model `qwen3.5:4b`).
- **Functionality**:
  - Generates TV commentary on every delivery.
  - Answers tactical questions via `POST /api/ai/chat`.
  - Robust 3.5s timeout with analytical heuristic fallback (Empirical Bayes matchup analysis + phase models).
- **Audit Finding**: Working and tested, but currently receives single-ball state rather than multi-over tactical narrative context.

---

## 3. Realistic Upgrade Assessment

### Can this repository be upgraded without a complete rewrite?
**YES, ABSOLUTELY.**

### Justification:
1. **Strong Foundational Core**: The DuckDB database, Parquet schemas, canonical delivery representation, WebSocket broadcast architecture, FastAPI routing, and baseline LightGBM training pipelines are cleanly designed, well-typed, and functional.
2. **Modular Decoupling**: The feed adapter pattern (`FeedAdapter`), research engine (`ResearchEngine`), and physics engine (`TrajectorySolver`) are decoupled from the API layer.
3. **What Needs Upgrading vs. Replacing**:
   - *Upgrade In-Place*: Expand `pipeline.py` to ingest T20I, ODI, and Test datasets from Cricsheet; fix data leakage in `train_models.py`; enrich AI copilot context.
   - *Replace Mock with Real*: Replace synthetic `LiveMatchScanner` in `live_discovery.py` and the stub in `HttpPollAdapter` with a verified live cricket API feed provider.
   - *Label Transparently*: Label simulated visual elements (pitch map, wagon wheel, Hawk-Eye trajectory) clearly in the UI.

A complete rewrite is unnecessary and counterproductive. An incremental 10-stage engineering upgrade will preserve existing strengths while elevating PitchIQ into an authentic, production-grade intelligence platform.
