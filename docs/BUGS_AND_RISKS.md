# PitchIQ – Bugs, Deficiencies, and Technical Risks (`BUGS_AND_RISKS.md`)

**Date**: 2026-11-30  
**Status**: Stage 0 Deep Inspection  
**Standard**: Strict product honesty & vulnerability classification.

---

## 1. Vulnerability & Deficiency Classification Table

| ID | Module / Component | Severity | Issue Summary |
| :--- | :--- | :---: | :--- |
| **BUG-01** | `pitchiq/engine/live_discovery.py` | **CRITICAL** | Mock simulated fixtures presented as real live matches. |
| **BUG-02** | `pitchiq/engine/adapters.py:HttpPollAdapter` | **HIGH** | Incomplete stub adapter without delivery parsing or emission. |
| **BUG-03** | `pitchiq/models/train_models.py` | **HIGH** | Data leakage in venue par scores, matchups, milestones, and encoders. |
| **BUG-04** | `pitchiq/engine/adapters.py:ManualScorerAdapter` | **MEDIUM** | Hardcoded 120-ball limit assuming all matches are 20-over T20s. |
| **BUG-05** | `pitchiq/data/pipeline.py` | **MEDIUM** | Ingests only IPL T20; no international T20, ODI, or Test coverage. |
| **BUG-06** | `pitchiq/web/static/index.html` | **MEDIUM** | Wagon Wheel and Pitch Map live view displays hardcoded static coordinates. |
| **BUG-07** | `pitchiq/engine/ball_tracking.py` | **LOW** | Docstrings and comments claim "Official Hawkeye LBW protocol". |
| **BUG-08** | `pitchiq/api/server.py` | **LOW** | Absence of rate limiting and client API key authentication. |

---

## 2. Granular Defect Reports

### BUG-01: Mock Live Match Discovery
- **Exact File Path**: `pitchiq/pitchiq/engine/live_discovery.py`
- **Function / Component**: `LiveMatchScanner._init_live_fixtures` and `scan_active_matches`
- **What is wrong**:
  `LiveMatchScanner` creates 4 hardcoded fixture dictionaries (`LIVE_INT_TEST_01`, `LIVE_T20_IPL_02`, `LIVE_ODI_CWC_03`, `LIVE_T20_BBL_04`). Every 10 seconds, `scan_active_matches()` advances the over/ball and assigns random runs (`runs = random.choice([0, 1, 2, 4, 6])`) and random bowling speeds (`random.uniform(132.0, 148.5)`).
- **Why it is wrong**:
  It generates synthetic, random cricket events and presents them to users as active ongoing live matches worldwide. This directly violates product data authenticity requirements.
- **Severity**: **CRITICAL**
- **Recommended Fix**:
  In Stage 2 and Stage 3, replace `LiveMatchScanner` with an authenticated real cricket API feed provider (e.g., Sportmonks, Roanuz, or CricketData.org). In Stage 2, badge all simulated components explicitly.
- **Dependencies**: Real cricket provider API key and canonical delivery normalizer.

---

### BUG-02: `HttpPollAdapter` Incomplete Polling Stub
- **Exact File Path**: `pitchiq/pitchiq/engine/adapters.py`
- **Function / Component**: `HttpPollAdapter.stream` (lines 263–275)
- **What is wrong**:
  The method sends an HTTP GET request to `self.endpoint_url`, receives raw JSON data, but contains placeholder comments:
  ```python
  # Convert response using user-defined field_mapping
  # Yield CanonicalDelivery if new ball detected
  ```
  It does not transform the payload into a `CanonicalDelivery` object or yield any deliveries.
- **Why it is wrong**:
  Users configuring `HttpPollAdapter` will observe an active connection status, but the live pipeline will never receive deliveries, resulting in a silent failure.
- **Severity**: **HIGH**
- **Recommended Fix**:
  Implement a dynamic schema mapper taking JSONPath expressions or field maps to extract required canonical delivery fields, validate duplicates with an event identifier hash, and yield validated instances.
- **Dependencies**: `pitchiq/data/schema.py` (`CanonicalDelivery`).

---

### BUG-03: Multi-Vector Data Leakage in Model Training Pipeline
- **Exact File Path**: `pitchiq/pitchiq/models/train_models.py`
- **Function / Component**: Feature engineering routines:
  1. `venue_par` calculation (lines 46–55)
  2. `prior_group` and `h2h` matchup aggregation (lines 170–192)
  3. `milestones` career stats (lines 240–248)
  4. `LabelEncoder.fit_transform` (lines 59–67)
- **What is wrong**:
  All four aggregates are computed over the full dataset `df` (which spans 2008 through 2024). When evaluating deliveries from the 2024 holdout test season, the feature vectors contain statistics computed from 2024 matches.
- **Why it is wrong**:
  Leaking future information into test set features violates statistical machine learning best practices and leads to overly optimistic generalization estimates.
- **Severity**: **HIGH**
- **Recommended Fix**:
  Refactor feature computation so all rolling features (venue par score, batter form, matchup stats, career milestones) are computed strictly as-of the match date or using training-split data (`df['season'] <= 2021`) exclusively.
- **Dependencies**: Pandas time-series rolling aggregations or DuckDB point-in-time window functions.

---

### BUG-04: Hardcoded 20-Over (120-Ball) Inning Constraints
- **Exact File Path**: `pitchiq/pitchiq/engine/adapters.py` & `pitchiq/pitchiq/engine/simulator.py`
- **Function / Component**: `ManualScorerAdapter.submit_ball` (line 184) and `PitchIQSimulator.simulate_innings` (line 77)
- **What is wrong**:
  Balls remaining is hardcoded to 120 balls:
  ```python
  balls_remaining = max(0, 120 - self.legal_balls)
  ```
- **Why it is wrong**:
  In a 50-over match (ODI), an innings has 300 legal balls. In a Test match, an innings has no pre-determined ball limit. If an ODI match is ingested or scored, calculations for required run rate, balls remaining, and Monte Carlo projections become completely invalid after 20 overs.
- **Severity**: **MEDIUM**
- **Recommended Fix**:
  Add `max_overs` or `format` to the match state model (`CanonicalMatch`). Compute `max_balls = 120 if format == 'T20' else (300 if format == 'ODI' else None)`.
- **Dependencies**: `pitchiq/data/schema.py`.

---

### BUG-05: Limited Dataset Scope (IPL T20 Only)
- **Exact File Path**: `pitchiq/pitchiq/data/pipeline.py`
- **Function / Component**: `extract_cricsheet_data`
- **What is wrong**:
  The extraction pipeline targets solely `ipl_json.zip`. While it contains 1,243 matches and 295,732 deliveries, it completely lacks international cricket (T20I, ODI, Test) and other major domestic leagues (BBL, PSL, CPL, County).
- **Why it is wrong**:
  PitchIQ cannot serve as a comprehensive cricket analytics platform if its database and models cannot process ODI and Test cricket matches.
- **Severity**: **MEDIUM**
- **Recommended Fix**:
  In Stage 1 and Stage 3, expand the Cricsheet ingestion pipeline to download and parse Cricsheet's multi-format archives (`t20s_json.zip`, `odis_json.zip`, `tests_json.zip`).
- **Dependencies**: Cricsheet download links and storage management.

---

### BUG-06: Hardcoded Coordinates in Center Studio Visualizers
- **Exact File Path**: `pitchiq/pitchiq/web/static/index.html`
- **Function / Component**: `drawLivePitchMap()` and `drawLiveWagonWheel()`
- **What is wrong**:
  The canvas functions render static arrays of mock coordinates (`spots` and `shots`). The live pitch map always displays 5 fixed spots (Yorker, Full, Good Length), and the wagon wheel always displays 6 fixed radial rays.
- **Why it is wrong**:
  Users viewing the live studio are given the impression that genuine ball-tracking landing points and field shot directions are being detected and plotted live.
- **Severity**: **MEDIUM**
- **Recommended Fix**:
  In Stage 2, add explicit labels: *"Simulated Demonstration Coordinates - Real-Time Hawk-Eye coordinates require tracking camera feed"*. In Stage 5, link shot sectors to actual wagon wheel data when supplied by providers.
- **Dependencies**: Frontend UI labeling.

---

### BUG-07: Proprietary Trademark Misattribution in Docstrings
- **Exact File Path**: `pitchiq/pitchiq/engine/ball_tracking.py`
- **Function / Component**: Module docstring (line 4) and `evaluate_lbw` docstring (line 175)
- **What is wrong**:
  Code comments reference "full Hawkeye-style" and "Official Hawkeye LBW protocol".
- **Why it is wrong**:
  "Hawk-Eye" is a registered trademark of Sony / Hawk-Eye Innovations Ltd. PitchIQ's tracking engine is an independent numerical physics approximation using aerodynamic drag and restitution equations, not Hawk-Eye optical multi-camera data.
- **Severity**: **LOW**
- **Recommended Fix**:
  Rename all occurrences in code, comments, docstrings, and UI to "Hawk-Eye-style LBW simulation".
- **Dependencies**: Text search and replace.

---

### BUG-08: Absence of API Key Protection & Rate Limiting
- **Exact File Path**: `pitchiq/pitchiq/api/server.py`
- **Function / Component**: REST endpoints (`/api/*`)
- **What is wrong**:
  All API routes and the `/ws/live` WebSocket endpoint are completely open without authentication tokens, API key validation, or request rate limiting.
- **Why it is wrong**:
  Exposing unauthenticated endpoints (especially computationally intensive simulation routes like `/api/predict/ball` or continuous learning `/api/learning/adapt`) to the public internet creates severe denial-of-service and resource exhaustion risks.
- **Severity**: **LOW** (in local development) / **HIGH** (in public production)
- **Recommended Fix**:
  Implement API key middleware or Bearer token validation for administrative routes (`/api/learning/adapt`), and add IP-based rate limiting via `slowapi`.
- **Dependencies**: `slowapi` or FastAPI dependency injection.
