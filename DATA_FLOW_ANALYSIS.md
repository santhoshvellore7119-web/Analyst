# PitchIQ – Data Flow & Pipeline Analysis (`DATA_FLOW_ANALYSIS.md`)

**Date**: 2026-11-30  
**Status**: Stage 0 Deep Inspection  
**Standard**: Field-by-field lineage, state transformations, type conversions, and lossy conversion audit.

---

## 1. End-to-End Data Pipeline Architecture

PitchIQ handles data across two distinct pipelines:
1. **The Historical Batch Pipeline**: Ingests raw match archives into Parquet files, populates DuckDB tables, and trains ML models.
2. **The Real-Time Event Pipeline**: Ingests live delivery events, maintains in-memory match states, triggers live model inference, and broadcasts telemetry packets.

```mermaid
flowchart LR
    subgraph HistoricalBatchPipeline ["Historical Batch Ingestion Pipeline"]
        RawZip["Cricsheet ipl_json.zip (JSON Match Files)"] --> Parser["pipeline.py: extract_cricsheet_data()"]
        PlayerCSV["2024_players_details.csv"] --> Parser
        Parser --> MatchesParquet["matches.parquet (1,243 rows)"]
        Parser --> DelivsParquet["deliveries.parquet (295,732 rows)"]
        MatchesParquet --> DuckDBTable["DuckDB matches table"]
        DelivsParquet --> DuckDBDeliv["DuckDB deliveries table"]
        DuckDBDeliv --> Views["DuckDB Analytical Views (player_batting/bowling_summary)"]
        DelivsParquet --> Trainer["train_models.py (LightGBM & Empirical Bayes)"]
        Trainer --> ModelArtifacts["ball_outcome_model.txt & matchups.json"]
    end

    subgraph RealTimePipeline ["Real-Time Event Processing Pipeline"]
        EventIn["User Input (Scorer) / Replay Frame"] --> Normalizer["CanonicalDelivery Pydantic Model"]
        Normalizer --> StateEngine["Match State Accumulator (Runs, Wickets, Overs, CRR, RRR)"]
        StateEngine --> FeatureExtractor["14-Dimensional Feature Vector"]
        FeatureExtractor --> LightGBMInference["LightGBM Booster.predict() (9-class probs)"]
        StateEngine --> MonteCarlo["simulator.py: simulate_innings() (500 iterations)"]
        StateEngine --> PhysicsSim["ball_tracker.py: simulate_delivery() (3D Euler)"]
        StateEngine --> FieldValidator["field_optimizer.py: validate_field() (ICC rules)"]
        StateEngine --> AICopilot["ai_copilot.py: generate_ball_commentary()"]
        LightGBMInference --> PacketBuilder["Assemble Telemetry Packet (JSON)"]
        MonteCarlo --> PacketBuilder
        PhysicsSim --> PacketBuilder
        FieldValidator --> PacketBuilder
        AICopilot --> PacketBuilder
        PacketBuilder --> WSHub["FastAPI WebSocket Hub (/ws/live)"]
        WSHub --> Browser["Studio DOM & Canvas Renderers"]
    end
```

---

## 2. Field-by-Field Lineage: Raw Cricsheet JSON to DuckDB

| Raw Cricsheet JSON Path | Canonical Column (`deliveries`) | DuckDB Type | Transformation / Logic | Lossy / Derived? |
| :--- | :--- | :--- | :--- | :--- |
| `info.dates[0]` | `date` | `VARCHAR` | Extracted first match date string | Direct string |
| `info.season` | `season` | `BIGINT` | Truncated to first 4 digits: `int(str(season)[:4])` | Cleaned year integer |
| `info.venue` | `venue` | `VARCHAR` | Raw venue string | Direct string |
| `innings[i].team` | `batting_team` | `VARCHAR` | Batting team name | Direct string |
| Opposite team in `info.teams`| `bowling_team` | `VARCHAR` | Derived: `team2 if batting == team1 else team1` | Derived |
| `overs[j].over` | `over` | `BIGINT` | Zero-indexed over number ($0-19$) | Direct integer |
| Loop index ($1-6$) | `ball` | `BIGINT` | Delivery sequence within the over ($1-n$) | Sequence index |
| `deliveries[k].batter` | `batter` | `VARCHAR` | Batter name | Direct string |
| `deliveries[k].bowler` | `bowler` | `VARCHAR` | Bowler name | Direct string |
| `deliveries[k].non_striker` | `non_striker` | `VARCHAR` | Non-striker name | Direct string |
| Metadata lookup | `batter_hand` | `VARCHAR` | Matched against `2024_players_details.csv` or keyword fallback | Enriched heuristic |
| Metadata lookup | `bowler_type` | `VARCHAR` | Pace, Off-spin, Leg-spin, Left-arm Spin/Pace | Enriched heuristic |
| `deliveries[k].runs.batter` | `batter_runs` | `BIGINT` | Runs scored off the bat ($0, 1, 2, 3, 4, 6$) | Direct integer |
| `deliveries[k].runs.extras` | `extra_runs` | `BIGINT` | Total extra runs conceded on delivery | Direct integer |
| `deliveries[k].runs.total` | `total_runs` | `BIGINT` | `batter_runs + extra_runs` | Direct integer |
| Key check in `wickets` | `is_wicket` | `BIGINT` | `1 if "wickets" in delivery else 0` | Boolean indicator |
| `deliveries[k].wickets[0].kind` | `wicket_kind` | `VARCHAR` | Caught, bowled, lbw, run out, stumped, etc. | Direct string |
| Cumulative accumulator | `current_score` | `BIGINT` | Running sum of `total_runs` prior to ball | State derived |
| Cumulative accumulator | `wickets` | `BIGINT` | Running sum of `is_wicket` prior to ball | State derived |
| Cumulative accumulator | `balls_bowled` | `BIGINT` | Count of legal deliveries (no wides, no no-balls) | State derived |
| Calculation | `balls_remaining` | `BIGINT` | `max(0, 120 - balls_bowled)` | Assumes 20-over T20 |
| Calculation | `crr` | `DOUBLE` | `current_score / (balls_bowled / 6.0)` | State derived |
| Innings 1 total + 1 | `target` | `BIGINT` | Set for 2nd innings; 0 for 1st innings | Game context |
| Calculation | `runs_needed` | `BIGINT` | `max(0, target - current_score)` | State derived |
| Calculation | `rrr` | `DOUBLE` | `runs_needed / (balls_remaining / 6.0)` | State derived |
| Categorical derivation | `phase` | `VARCHAR` | `powerplay` ($<6$), `middle` ($6-14$), `death` ($15-19$) | Derived string |
| Multi-class derivation | `outcome_class` | `BIGINT` | 0: dot, 1: 1, 2: 2, 3: 3, 4: 4, 6: 6, 7: wkt, 8: extra | Target label |

---

## 3. Real-Time Telemetry Transformation Flow

When a ball is processed live in `LiveFeedManager`:

```mermaid
sequenceDiagram
    participant User as Scorer / Feed
    participant FeedMgr as LiveFeedManager
    participant ML as LightGBM Booster
    participant MC as Monte Carlo Simulator
    participant Phys as TrajectorySolver
    participant AI as AICricketCopilot
    participant WS as WebSocket Hub
    participant UI as Browser DOM

    User->>FeedMgr: submit_ball(runs, extras, wicket, ...)
    Note over FeedMgr: Normalize to CanonicalDelivery
    FeedMgr->>ML: get_ball_outcome_probs(state)
    ML-->>FeedMgr: 9-class probability vector
    FeedMgr->>MC: simulate_innings(state, n_sims=500)
    MC-->>FeedMgr: Win Prob (52.4%), Projected P50 (178)
    FeedMgr->>Phys: simulate_delivery(speed, swing, bounce)
    Phys-->>FeedMgr: 3D coordinates & LBW verdict
    FeedMgr->>AI: generate_ball_commentary(deliv, sim)
    AI-->>FeedMgr: TV commentary & tactical plan
    Note over FeedMgr: Assemble JSON Telemetry Packet
    FeedMgr->>WS: Broadcast packet to all clients
    WS->>UI: Receive packet via WebSocket
    Note over UI: Update Score Ribbon, Win Bar, AI stream, Canvas
```

---

## 4. Analysis of Lossy Conversions & Data Gaps

1. **Absence of Ball Trajectory Coordinates**:
   - Cricsheet JSON records scores, dismissals, and players, but records zero spatial coordinates (pitching point $x,y$, bounce height $z$, release angle, impact point, or boundary shot angle).
   - *Impact*: In the existing system, 3D trajectories and wagon wheel rays are generated mathematically by the simulator and rendered on canvas, rather than originating from sensor feeds.
2. **Loss of Non-Striker Run-Out Details**:
   - When a run-out occurs, Cricsheet identifies the dismissed player, but does not record which end the stumps were broken or player positions on the pitch.
3. **Player Name Disambiguation**:
   - Player names in Cricsheet are typically formatted as `V Kohli`, `JJ Bumrah`, `MS Dhoni`. `pipeline.py` uses string normalization without unique Cricinfo/Cricsheet player IDs.
   - *Risk*: Risk of name collisions across different players with identical initials in international datasets.
4. **Hardcoded Phase Boundaries**:
   - `phase` is derived strictly by over numbers ($0-5, 6-14, 15-19$). In ODI cricket, powerplays follow a different 3-phase structure (Overs 1-10, 11-40, 41-50), and in Test cricket, match progression is structured by session and day rather than powerplay/death overs.
