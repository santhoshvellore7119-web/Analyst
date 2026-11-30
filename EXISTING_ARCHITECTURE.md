# PitchIQ – Existing System Architecture (`EXISTING_ARCHITECTURE.md`)

**Date**: 2026-11-30  
**Status**: Stage 0 Deep Architecture Audit  
**Scope**: Component topology, execution flows, API contracts, data stores, concurrency model, and lifecycle management.

---

## 1. High-Level Architectural Topology

PitchIQ follows a modular, event-driven architecture designed to decouple live ingestion, predictive inference, analytical queries, and visual presentation:

```mermaid
flowchart TD
    subgraph ClientLayer ["Client Layer (Browser SPA)"]
        UI["Broadcast Telemetry Studio (HTML5/Tailwind/Canvas)"]
        WSClient["WebSocket Client (/ws/live)"]
        RESTClient["REST API Client (Fetch/JSON)"]
    end

    subgraph APILayer ["FastAPI Gateway (Uvicorn ASGI)"]
        Router["REST Router (/api/*)"]
        WSEndpoint["WebSocket Hub (/ws/live)"]
        Lifespan["Async Lifespan & Background Workers"]
    end

    subgraph EngineLayer ["Core Analytics & Intelligence Engines"]
        LiveManager["LiveFeedManager (Pub/Sub & Telemetry)"]
        ReplayEng["MatchReplayEngine"]
        ScorerEng["ManualScorerAdapter"]
        ResearchEng["ResearchEngine (Multi-Format Dossiers)"]
        SimEng["PitchIQSimulator (Monte Carlo 500x)"]
        PhysicsEng["TrajectorySolver (3D Aerodynamics)"]
        FieldEng["FieldOptimizer (ICC Rules & Gaps)"]
        AICopilot["AICricketCopilot (Local Ollama qwen3.5:4b)"]
        NLQueryEng["PitchIQQueryEngine (Safe Parameterized SQL)"]
    end

    subgraph DataStorage ["Data & Model Storage"]
        DuckDB[(pitchiq.duckdb - Read-Only Connection Pool)]
        Parquet[(matches.parquet / deliveries.parquet)]
        LightGBM[(ball_outcome_model.txt & model_meta.json)]
        Matchups[(matchups.json - Empirical Bayes M=30)]
        Ledger[(reports/adaptation_ledger.json)]
    end

    subgraph ExternalServices ["External Local Daemons"]
        OllamaServer["Ollama Daemon (http://localhost:11434)"]
    end

    UI --> RESTClient
    UI --> WSClient
    RESTClient --> Router
    WSClient --> WSEndpoint

    WSEndpoint <--> LiveManager
    Router --> LiveManager
    Router --> ResearchEng
    Router --> NLQueryEng
    Router --> AICopilot

    LiveManager --> ScorerEng
    LiveManager --> ReplayEng
    LiveManager --> SimEng
    LiveManager --> PhysicsEng
    LiveManager --> FieldEng
    LiveManager --> AICopilot

    ResearchEng --> DuckDB
    NLQueryEng --> DuckDB
    ReplayEng --> DuckDB
    SimEng --> LightGBM
    AICopilot --> OllamaServer
```

---

## 2. End-to-End Execution Flows

### 2.1. Live Ball Ingestion & Telemetry Broadcast Flow
1. **Event Trigger**: A ball event is received via:
   - User input on `POST /api/scorer/submit` (`ManualScorerAdapter`), or
   - Historical playback step in `ReplayAdapter`.
2. **Canonical Normalization**: The raw payload is mapped into a strictly validated `CanonicalDelivery` Pydantic model.
3. **Situational Feature Extraction**: Pre-delivery game state is computed:
   - `over`, `ball`, `current_score`, `wickets`, `legal_balls`
   - `crr = current_score / (legal_balls / 6.0)`
   - `balls_remaining = max(0, 120 - legal_balls)`
   - `runs_needed = max(0, target - current_score)`
   - `rrr = runs_needed / (balls_remaining / 6.0)`
4. **Predictive Inference (`LiveFeedManager.process_delivery`)**:
   - `simulator.get_ball_outcome_probs(state)`: LightGBM evaluates 14 situational features and outputs a 9-class probability distribution.
   - `simulator.simulate_innings(state, n_sims=500)`: Vectorized forward simulation calculates final score distributions ($p10, p50, p90$) and win probability.
   - `ball_tracker.simulate_delivery(...)`: Solves 3D aerodynamic equations of motion (drag, gravity, swing, pitch bounce) and evaluates LBW.
   - `field_optimizer.validate_field(...)`: Verifies ICC restriction compliance and detects gaps.
   - `ai_copilot.generate_ball_commentary(...)`: Ollama generates broadcast TV commentary and tactical recommendations.
5. **Telemetry Packaging & WebSocket Broadcast**:
   - Packet assembly: delivery state, simulation projections, win probability, outcome bars, trajectory, AI commentary, and measured latency (`pipeline_latency_ms`).
   - Dispatched asynchronously across all active client WebSocket connections (`/ws/live`).
6. **Frontend Visual Rendering**:
   - Updates broadcast scoreboard ribbon (Score, CRR, RRR, Win Bar).
   - Appends ball chip (`•`, `1`, `4`, `6`, `W`, `Wd`) to the recent deliveries strip.
   - Re-renders active center studio canvas (Worm, Pitch Map, Wagon Wheel, or Field Gaps).
   - Streams AI commentary into the tactical console.

---

### 2.2. Historical Match Research Flow
1. User filters matches by season, team, or venue on the Historical Research Lab tab.
2. Frontend calls `GET /api/research/matches?season=...&team=...`.
3. `ResearchEngine` opens `pitchiq.duckdb` in strict read-only mode and executes parameterized queries.
4. User selects a match dossier: `GET /api/research/match/{match_id}/analytics`.
5. DuckDB returns:
   - Complete innings 1 and 2 batting scorecards (runs, balls, 4s, 6s, SR, dismissal description).
   - Complete bowling scorecards (overs, maidens, runs, wickets, economy).
   - Over-by-over cumulative worm chart (`MAX(current_score)` per over).
   - Phase comparisons (Powerplay vs Middle vs Death).
   - High-impact turning points (wickets and boundaries).
6. Rendered instantly on high-density cards without backend re-computation.

---

### 2.3. Safe Natural Language to SQL Query Flow
1. User enters natural language question: e.g., *"Top 10 run scorers in death overs"*.
2. Frontend posts query to `POST /api/query/nl`.
3. `PitchIQQueryEngine.compile_query(q)`:
   - Matches intent patterns using regex.
   - Compiles safe, parameterized SQL template with positional placeholders (`?`).
   - Validates that SQL begins with `SELECT` or `WITH` and contains no semicolons or mutation verbs (`DROP`, `INSERT`, `UPDATE`, `DELETE`, `ALTER`).
4. Executes query against DuckDB read-only connection pool with parameters.
5. Formats tabular output (capped at 200 rows) and returns to client for responsive rendering.

---

## 3. Concurrency, Lifespan & State Management

- **ASGI Web Server**: Uvicorn running FastAPI on an asynchronous event loop (`asyncio`).
- **Lifespan Management**:
  - `lifespan(app)` startup hook establishes active adapter connection and launches the background ingestion loop (`live_feed.start()`).
  - Graceful shutdown cancels background tasks and closes adapter sockets.
- **WebSocket Pub/Sub Layer**:
  - `LiveFeedManager` maintains an internal `set[WebSocket]` of active clients.
  - Automatically unregisters disconnected sockets upon `WebSocketDisconnect` exceptions.
- **Database Concurrency**:
  - `pitchiq.duckdb` is accessed via ephemeral read-only connections (`duckdb.connect(DUCKDB_PATH, read_only=True)`) per request to avoid multi-threaded writer locks.

---

## 4. API Endpoint Contracts

| Path | Verb | Purpose | Primary Data Dependency |
| :--- | :--- | :--- | :--- |
| `/health` | GET | System health, uptime, active adapter | Internal memory state |
| `/metrics` | GET | p50/p95 latency, active WS connections | Telemetry latency buffer |
| `/ws/live` | WS | Real-time live ball delivery broadcast | LiveFeedManager queue |
| `/api/scorer/submit` | POST | Ingest manual ball from live scorer | ManualScorerAdapter |
| `/api/scorer/reset` | POST | Reset scorer state to over 0.0 | ManualScorerAdapter |
| `/api/predict/ball` | POST | Ad-hoc next ball outcome probabilities | LightGBM native model |
| `/api/simulate/tracking` | POST | 3D ball trajectory physics simulation | TrajectorySolver |
| `/api/matchup` | POST | Batter vs bowler head-to-head stats | `matchups.json` & DuckDB fallback |
| `/api/query/nl` | POST | Natural language to parameterized SQL | DuckDB read-only |
| `/api/matches` | GET | Available historical replay matches | DuckDB matches table |
| `/api/replay/control` | POST | Pause/resume/step replay engine | MatchReplayEngine |
| `/api/live/scanner` | GET | List discovered live matches | LiveMatchScanner |
| `/api/live/connect` | POST | Connect live feed to discovered match | LiveMatchScanner & LiveFeed |
| `/api/research/filters` | GET | Filter dropdown values (seasons/teams) | DuckDB distinct queries |
| `/api/research/matches` | GET | Paginated historical match search | DuckDB matches table |
| `/api/research/match/{id}/analytics` | GET | Match dossier (scorecards, worms) | DuckDB deliveries table |
| `/api/learning/adapt` | POST | Trigger daily incremental model training | ContinuousLearner & LightGBM |
| `/api/learning/history` | GET | Audit log of model adaptations | `reports/adaptation_ledger.json` |
| `/api/ai/chat` | POST | Contextual tactical AI analyst queries | AICricketCopilot & Ollama |

---

## 5. Architectural Strengths vs Architectural Deficits

### Strengths:
1. **Decoupled Adapter Model**: `FeedAdapter` allows transparent swapping of data sources without rewriting downstream simulation or UI logic.
2. **Native Model Serialization**: Zero Python pickles in the production model path. LightGBM text models and JSON metadata prevent arbitrary code execution vulnerabilities.
3. **Fast Read-Only Analytics**: DuckDB provides columnar scan performance across 295,000+ deliveries in under 5ms without external database server overhead.
4. **Resilient AI Copilot**: Ollama local LLM integration is protected by strict request timeouts and rule-based analytical fallbacks.

### Deficits to be Resolved in Subsequent Stages:
1. **Limited Format Hardcoding**: State tracking currently assumes 20 overs (120 legal balls) and does not support 50-over ODIs or multi-innings Test matches.
2. **Simulated Live Discovery**: `live_discovery.py` uses random generators rather than an authenticated external cricket data provider.
3. **No Incremental Data Ingestion**: Rebuilding Cricsheet data requires a full drop-and-recreate of the DuckDB database.
4. **Missing Shot Coordinates**: Spatial analytics (wagon wheel, pitch map) use synthetic coordinates because the underlying Cricsheet data does not contain spatial tracking points.
