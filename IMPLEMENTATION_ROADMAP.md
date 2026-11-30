# PitchIQ – Product Engineering Implementation Roadmap (`IMPLEMENTATION_ROADMAP.md`)

**Date**: 2026-11-30  
**Status**: Stage 0 Deep Inspection & Planning  
**Execution Model**: 10-Stage Sequential Product Upgrade with strict stage-by-stage verification.

---

## Roadmap Overview

```mermaid
flowchart TD
    Stage0["Stage 0: Repository Audit & Technical Planning (DONE)"] --> Stage1["Stage 1: Architecture & Multi-Format Data Foundation"]
    Stage1 --> Stage2["Stage 2: Real Cricket API Integration & Provider Abstraction"]
    Stage2 --> Stage3["Stage 3: Automatic Live Ball-by-Ball Ingestion"]
    Stage3 --> Stage4["Stage 4: Cricket Rules Match-State Engine"]
    Stage4 --> Stage5["Stage 5: Advanced Cricket Analytics"]
    Stage5 --> Stage6["Stage 6: Multi-Format ML Prediction Engine (Zero-Leakage)"]
    Stage6 --> Stage7["Stage 7: Context-Grounded AI Cricket Analyst"]
    Stage7 --> Stage8["Stage 8: Broadcast Studio Dashboard & UX Polish"]
    Stage8 --> Stage9["Stage 9: Real-World Match Validation & Verification"]
    Stage9 --> Stage10["Stage 10: Production Hardening & Deployment"]
```

---

## Detailed Stage Plans

### Stage 1: Architecture and Multi-Format Data Foundation
- **Primary Objective**: Establish clean multi-format data storage and canonical schemas without disrupting working IPL functionality.
- **Components Affected**: `pitchiq/data/pipeline.py`, `pitchiq/data/schema.py`, DuckDB tables.
- **Key Actions**:
  1. Expand `pipeline.py` to ingest international Cricsheet datasets (`t20s_json.zip`, `odis_json.zip`, `tests_json.zip`).
  2. Add `match_format` column (`T20`, `ODI`, `TEST`) to all matches and deliveries.
  3. Update `CanonicalDelivery` and `CanonicalMatch` schemas to handle 50-over and Test multi-innings attributes.
  4. Design migration scripts ensuring zero loss of existing 1,243 IPL matches.
- **Deliverables**: `ARCHITECTURE.md`, `DATABASE_DESIGN.md`, updated `pipeline.py`, multi-format data tests.
- **Acceptance Criterion**: Row counts per format reported; automated tests verify data consistency across formats.

---

### Stage 2: Real Cricket API Integration
- **Primary Objective**: Connect PitchIQ to legitimate external sports data providers for real match discovery.
- **Components Affected**: `pitchiq/engine/adapters.py`, `pitchiq/engine/live_discovery.py`, `.env.example`.
- **Key Actions**:
  1. Author `PROVIDER_COMPARISON.md` evaluating CricketData.org, Sportmonks, and Roanuz on rate limits, latency, and format coverage.
  2. Implement `LiveFeedProvider` interface with methods: `get_live_matches()`, `get_match_scorecard()`, `stream_deliveries()`.
  3. Implement first concrete provider adapter using external API credentials stored in `.env`.
  4. Implement data normalizer converting provider JSON to `CanonicalDelivery`.
  5. Add exponential back-off and circuit breakers for HTTP 429 and 5xx errors.
- **Deliverables**: `PROVIDER_COMPARISON.md`, `LIVE_DATA_INTEGRATION.md`, concrete provider adapter, API integration tests.
- **Acceptance Criterion**: PitchIQ discovers and retrieves real ongoing matches from an authorized provider without synthetic fallbacks.

---

### Stage 3: Automatic Live Ball-by-Ball Ingestion
- **Primary Objective**: Continuous background delivery ingestion updating the live state without manual scoring.
- **Components Affected**: `pitchiq/engine/live_feed.py`, `pitchiq/engine/adapters.py`, WebSocket layer.
- **Key Actions**:
  1. Build an asynchronous ingestion worker polling or streaming new deliveries.
  2. Implement an idempotent delivery deduplicator using provider event IDs to handle delayed or repeated events.
  3. Remove mock random generators from `live_discovery.py`.
  4. Broadcast live deliveries over WebSocket `/ws/live` to update the dashboard.
- **Deliverables**: `LIVE_INGESTION.md`, live ingestion worker, deduplication unit tests.
- **Acceptance Criterion**: Selecting an ongoing match automatically streams incoming balls to the dashboard with zero duplicates.

---

### Stage 4: Cricket Rules Match-State Engine
- **Primary Objective**: Build a robust, rules-correct central match state machine for T20, ODI, and Test cricket.
- **Components Affected**: `pitchiq/engine/state_engine.py` (new), `adapters.py`, `simulator.py`.
- **Key Actions**:
  1. Implement distinct state trackers: `T20MatchState`, `ODIMatchState`, `TestMatchState`.
  2. Account for strike changes, extras (wides, no-balls, byes, leg-byes), bowler spell limits, and innings transitions.
  3. Support DLS revised targets and DRS wicket reversals.
  4. Add state replay to reconstruct scorecards from delivery history.
- **Deliverables**: `CRICKET_RULES_ENGINE.md`, state engine module, comprehensive rules test suite.
- **Acceptance Criterion**: Reconstructed match scores match official scorecards across 50 completed matches with zero discrepancies.

---

### Stage 5: Advanced Cricket Analytics Engine
- **Primary Objective**: Extract meaningful cricket intelligence from ball-by-ball delivery data.
- **Components Affected**: `pitchiq/engine/research_engine.py`, `pitchiq/engine/analytics.py` (new).
- **Key Actions**:
  1. Implement batting analytics: scoring zones, boundary%, dot%, pace vs spin splits, pressure performance.
  2. Implement bowling analytics: economy by phase, bowling strike rate, boundary-conceded%, phase breakdowns.
  3. Calculate match metrics: momentum shift indicator, collapse probability, chasing difficulty.
  4. Ensure spatial views (wagon wheel, pitch map) clearly distinguish between genuine coordinates and model heuristics.
- **Deliverables**: `ANALYTICS_ENGINE.md`, analytics calculation unit tests.
- **Acceptance Criterion**: Every metric has documented mathematical definitions and passes automated verification tests.

---

### Stage 6: Multi-Format ML Prediction Engine (Zero Leakage)
- **Primary Objective**: Build scientifically validated, leakage-free predictive models across T20, ODI, and Test formats.
- **Components Affected**: `pitchiq/models/train_models.py`, `pitchiq/engine/simulator.py`.
- **Key Actions**:
  1. Eliminate all 4 leakage vectors identified in Stage 0 (`venue_par`, `matchups`, `milestones`, `LabelEncoder`) by computing features strictly as-of match dates.
  2. Build separate models:
     - T20/ODI Next-Ball Outcome model (LightGBM).
     - Win Probability model across innings phases.
     - Test match Session & Inning Outcome model (win/draw/loss).
  3. Benchmark against naive frequency baselines and logistic regression.
  4. Generate reliability plots and calibration curves.
- **Deliverables**: `ML_MODEL_DOCUMENTATION.md`, format-specific model cards, reproducible training scripts.
- **Acceptance Criterion**: All models beat empirical baselines on held-out test splits without future-data leakage.

---

### Stage 7: Context-Grounded AI Cricket Analyst
- **Primary Objective**: Transform the local Ollama LLM copilot into a context-grounded strategic analyst.
- **Components Affected**: `pitchiq/engine/ai_copilot.py`, `/api/ai/chat`.
- **Key Actions**:
  1. Feed multi-over narrative context (recent over run rates, wicket falls, matchup history) into prompts.
  2. Ground every factual claim in underlying PitchIQ analytics; instruct model to state "Data Unavailable" rather than inventing statistics.
  3. Add specialized analytical queries: death-over plans, wicket trap suggestions, collapse diagnostics.
  4. Implement response caching and asynchronous execution to ensure zero blocking of the live WebSocket stream.
- **Deliverables**: AI prompt templates, structured output parser, grounded evaluation test suite.
- **Acceptance Criterion**: AI outputs tactical insights verified by underlying database statistics on historical test cases.

---

### Stage 8: Premium Broadcast Dashboard & UX Polish
- **Primary Objective**: Elevate the UI into a broadcast-caliber desktop software suite.
- **Components Affected**: `pitchiq/web/static/index.html`.
- **Key Actions**:
  1. Add persistent badges across all panels: `LIVE (API)`, `REPLAY (HISTORICAL)`, `SIMULATED (PHYSICS)`.
  2. Add format selector pills (`IPL`, `T20I`, `ODI`, `TEST`) to filter data across all views.
  3. Implement responsive layout with loading skeletons, connection status indicators, and graceful empty/error states.
  4. Retain 3-column broadcast telemetry studio layout and interactive AI analyst console.
- **Deliverables**: `UI_DOCUMENTATION.md`, updated frontend templates, visual verification artifacts.
- **Acceptance Criterion**: All buttons, filters, tabs, and charts operate seamlessly without layout jank or console errors.

---

### Stage 9: Full System Testing & Real-World Match Validation
- **Primary Objective**: Verify end-to-end platform accuracy against genuine live and historical cricket matches.
- **Components Affected**: `tests/`, test fixtures.
- **Key Actions**:
  1. Execute integration tests with recorded genuine provider match payloads.
  2. Compare reconstructed scorecards for completed T20, ODI, and Test matches against official records.
  3. Perform load and resilience testing (network interruption, reconnect with back-off, duplicate balls).
  4. Author comprehensive test and security audits.
- **Deliverables**: `TEST_REPORT.md`, `REAL_MATCH_VALIDATION.md`, `DATA_ACCURACY_REPORT.md`, `SECURITY_AUDIT.md`.
- **Acceptance Criterion**: End-to-end ingestion, simulation, and dashboard updates succeed without errors or data corruption.

---

### Stage 10: Production Hardening & Deployment
- **Primary Objective**: Package PitchIQ for reliable, production-ready public deployment.
- **Components Affected**: Docker configurations, deployment scripts, documentation.
- **Key Actions**:
  1. Containerize application with `Dockerfile` and `docker-compose.yml`.
  2. Configure environment management (`.env`, secret validation, production configs).
  3. Add API rate-limiting middleware, CORS hardening, and health check probes.
  4. Complete comprehensive deployment and operations documentation.
- **Deliverables**: `PRODUCTION_READINESS_REPORT.md`, `INSTALLATION.md`, `DEPLOYMENT.md`, `API_DOCUMENTATION.md`.
- **Acceptance Criterion**: Containerized PitchIQ launches on clean host, passes health checks, and demonstrates end-to-end live flow.
