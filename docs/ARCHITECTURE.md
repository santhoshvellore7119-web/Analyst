# PitchIQ Target Architecture (Stage 1)

## 1. System Vision & Objectives

PitchIQ is a professional, production-grade cricket intelligence platform engineered to discover live international and domestic matches, ingest genuine ball-by-ball telemetry, maintain formal match state across multiple formats (IPL, T20, ODI, Test), compute calibrated real-time predictions, and deliver tactical insights powered by an AI analyst engine.

The platform is designed around strict separation of concerns, deterministic data flow, and absolute analytical honesty:
1. **Unidirectional Event Flow**: External match feeds are ingested, normalized into canonical schemas, processed sequentially by a deterministic state engine, and emitted to storage and subscribers.
2. **Multi-Format Native**: First-class support for limited-overs cricket (T20, ODI) and multi-day cricket (Test, first-class) without shoehorning multi-day games into limited-overs assumptions.
3. **Decoupled Analytical Engine**: ML predictions, Monte Carlo simulations, and AI narrative synthesis consume standardized match state snapshots without mutating core game state.
4. **Honest Labeling & Provenance**: Every metric, trajectory, and predictive output carries strict provenance badges (`LIVE`, `HISTORICAL`, `REPLAY`, `SIMULATED`). Trajectory graphics are explicitly simulated physics models, never misrepresented as proprietary Hawk-Eye tracking.

---

## 2. High-Level Component Architecture

```mermaid
flowchart TD
    subgraph Data Sources [External Feeds & Providers]
        P1[Cricbuzz / Web APIs]
        P2[Cricsheet Historical Archives]
        P3[Manual Scorer / Replay Feeds]
    end

    subgraph Ingestion Layer [Data Ingestion & Normalization]
        ADAPTERS[Provider Adapters Engine]
        DEDUP[SHA-256 Deduplication & Canonical Normalizer]
    end

    subgraph State Engine [Core Match-State Machine]
        SM[MatchStateManager]
        RULES[Format-Aware Rules Engine\nT20 | ODI | TEST]
        ROT[Strike & Bowler Tracker]
        PART[Partnership & FOW Tracker]
    end

    subgraph Storage [Persistence & Storage Layer]
        DUCKDB[(DuckDB Relational Engine)]
        PARQUET[(Parquet Columnar Files)]
        LIVE_CACHE[(In-Memory Active Match Cache)]
    end

    subgraph Intelligence [Analytics & Prediction Layer]
        WIN_PROB[Format Win Probability Models]
        SIM[Monte Carlo Innings Simulator]
        MATCHUP[Bayesian Matchup Shrinkage]
        AI_ANALYST[Local Ollama Tactical Analyst]
    end

    subgraph API & UI [Serving & Presentation Layer]
        FASTAPI[FastAPI REST & Streaming Server]
        SPA[PitchIQ SPA Dashboard\nWagon Wheel | Pitch Map | Worm]
    end

    Data Sources --> ADAPTERS
    ADAPTERS --> DEDUP
    DEDUP --> SM
    SM --> RULES
    SM --> ROT
    SM --> PART
    SM --> DUCKDB
    SM --> LIVE_CACHE
    DUCKDB -.-> PARQUET
    LIVE_CACHE --> WIN_PROB
    LIVE_CACHE --> SIM
    LIVE_CACHE --> MATCHUP
    LIVE_CACHE --> AI_ANALYST
    LIVE_CACHE --> FASTAPI
    WIN_PROB --> FASTAPI
    SIM --> FASTAPI
    AI_ANALYST --> FASTAPI
    FASTAPI --> SPA
```

---

## 3. Subsystem Breakdown

### 3.1 Data Ingestion & Provider Abstraction
The ingestion layer abstracts diverse external data formats into a uniform representation:
- **`BaseProviderAdapter` Interface**: All external feeds (Cricbuzz, Cricinfo scrapers, Cricsheet archives, manual scorer) implement a standardized contract:
  - `discover_live_matches() -> list[CanonicalMatch]`
  - `fetch_match_details(match_id) -> CanonicalMatch`
  - `fetch_ball_by_ball(match_id, since_event_id=None) -> list[CanonicalDelivery]`
- **Event Deduplication**: Each delivery calculates an idempotent SHA-256 signature from:
  $$\text{event\_id} = \text{SHA256}(\text{match\_id} \mathbin{\Vert} \text{innings} \mathbin{\Vert} \text{over} \mathbin{\Vert} \text{ball} \mathbin{\Vert} \text{extra\_type})$$
  This guarantees zero duplicated balls during network reconnection, polling jitter, or re-ingestion.

### 3.2 Format-Aware Match-State Machine (`MatchStateManager`)
The state engine maintains absolute consistency with the Laws of Cricket (MCC):
- **Overs & Legal Deliveries**:
  - Wides and No-balls do not advance the legal ball count ($ball\_seq$ increments, but $legal\_ball$ does not).
  - T20: 20 overs max per innings (120 legal balls).
  - ODI: 50 overs max per innings (300 legal balls).
  - Test: Unlimited overs, structured into 4 innings with Sessions (Morning, Afternoon, Evening) and Days (1 to 5).
- **Strike & Bowler Mechanics**:
  - Strike rotates automatically on odd runs scored off the bat, byes, or leg-byes.
  - No strike rotation on boundaries (4 or 6) or even runs.
  - Strike rotates automatically at the end of each valid 6-ball over.
  - Consecutive overs cannot be bowled by the same bowler.
- **Wicket & Partnership Accounting**:
  - Continuous tracking of active batting partnerships (runs, balls faced).
  - Fall-of-wickets (FOW) timeline tracking total score, over, and dismissed batsman.
  - Dismissals: Caught, Bowled, LBW, Run Out, Stumped, Hit Wicket, Retired Hurt.
- **Innings Transitions**:
  - Automatic transition when an innings is completed (all 10 wickets down, maximum overs bowled, or declaration in Test).
  - In limited overs, target is set ($target = innings_1\_runs + 1$), and match ends when target is reached or overs expire.

### 3.3 Storage Architecture (DuckDB + Parquet)
PitchIQ uses DuckDB as its primary embedded OLAP engine:
- High-throughput analytical queries over hundreds of thousands of historical balls in milliseconds.
- Strict relational schema for active entities (`matches`, `teams`, `players`, `innings`, `deliveries`, `match_events`, `predictions`).
- Clean Parquet export pipelines enabling partitioned long-term historical analysis:
  `data/processed/{format}/{year}/{match_id}.parquet`.
- ACID compliance and idempotent upsert support via DuckDB appends and transaction blocks.

### 3.4 Predictive & Machine Learning Subsystems
- **Limited-Overs Win Probability (T20 & ODI)**: Calibrated LightGBM models trained on historical match situations (runs required, balls remaining, wickets in hand, batting team Elo, venue characteristics).
- **Test Match Dynamics**: Multi-day session transition model estimating Win/Draw/Loss and projected innings totals based on pitch deterioration, follow-on scenarios, and run rates.
- **Bayesian Matchup Engine**: Batter vs. bowler head-to-head records shrunk towards league-wide priors using empirical Bayes to avoid small-sample distortion.
- **Monte Carlo Innings Simulator**: Ball-outcome probabilistic simulator projecting score distributions, 50+/100+ player probabilities, and top scorer likelihoods.

### 3.5 AI Cricket Analyst Subsystem
- Powered by a local Ollama model instance (e.g. `llama3.2`, `qwen2.5`, or `claude-code`).
- Generates tactical briefs and contextual commentary:
  - Critical phase assessments (Powerplay, Middle Overs, Death Overs).
  - Matchup vulnerabilities (e.g. "Batter averages 14.2 against left-arm pace pitching on off-stump in the first 10 balls").
  - Strategic field placement and bowling change recommendations.

### 3.6 Frontend SPA & Visual Analytics
- Real-time responsive web interface consuming REST endpoints and streaming events.
- Interactive visualizations:
  - **Wagon Wheel**: True 360° field distribution based on shot zone telemetry.
  - **Pitch Map**: Delivery pitch lengths (yorker, full, good, short) and lines (outside off, on stumps, down leg).
  - **Worm & Run Rate Graphs**: Comparative innings trajectories with powerplay zones and wicket markers.
  - **Real-Time Probability Gauge**: Dynamic live win probability display with confidence intervals.
  - **Honest Provenance Badges**: Highlighting whether the display is `[LIVE]`, `[HISTORICAL]`, `[REPLAY]`, or `[SIMULATED]`.

---

## 4. Architectural Boundaries & Security

1. **No External Secrets in Code**: All API credentials, endpoints, and provider tokens reside strictly in `.env` (with `.env.example` committed).
2. **Read-Only / Sandboxed Ingestion**: Scrapers and API clients operate with backoff, jitter, and circuit-breaking to respect rate limits.
3. **Deterministic Testing**: All state engine calculations, schema transformations, and prediction inputs have 100% deterministic unit tests without network dependencies.
