# PitchIQ Database Design (Stage 1)

## 1. Overview & Technology Choice

PitchIQ employs **DuckDB** as its embedded analytical database engine. DuckDB provides vectorized columnar execution, zero-copy Parquet integration, native SQL support, ACID transaction semantics, and millisecond analytical aggregations across millions of delivery records without requiring a heavyweight database daemon.

For long-term cold storage and model training, historical match data is exported and partitioned into columnar Parquet files under `pitchiq/data/processed/{format}/{year}/{match_id}.parquet`.

---

## 2. Relational Schema Architecture

The relational schema is defined and migrated via `pitchiq.data.database.DatabaseManager`. It comprises 11 core tables and 3 analytical views designed for high-concurrency read queries and fast incremental batch ingestion.

```mermaid
erDiagram
    PROVIDERS ||--o{ MATCHES : "discovered_by"
    MATCHES ||--|{ INNINGS : "contains"
    MATCHES ||--o{ MATCH_EVENTS : "emits"
    MATCHES ||--o{ PREDICTIONS : "evaluates"
    MATCHES ||--o{ ANALYTICS_SNAPSHOTS : "snapshots"
    INNINGS ||--|{ DELIVERIES : "records"
    TEAMS ||--o{ MATCHES : "competes_in"
    PLAYERS ||--o{ DELIVERIES : "faces_or_bowls"
    MATCHES ||--o{ BATTING_STATISTICS : "summarizes"
    MATCHES ||--o{ BOWLING_STATISTICS : "summarizes"

    MATCHES {
        string match_id PK
        string format
        string status
        string match_title
        string series_name
        string venue
        string city
        timestamp start_time
        string toss_winner
        string toss_decision
    }

    INNINGS {
        string innings_id PK
        string match_id FK
        int innings_number
        string batting_team_id
        string bowling_team_id
        int runs
        int wickets
        int legal_balls
    }

    DELIVERIES {
        string event_id PK
        string match_id FK
        int innings FK
        int over
        int ball
        int ball_seq
        string batter_id
        string non_striker_id
        string bowler_id
        int runs_batter
        int runs_extras
        int runs_total
        boolean is_wicket
        string dismissal_kind
    }
```

---

## 3. Detailed Table Specifications

### 3.1 `providers`
Tracks data sources (e.g. Cricbuzz, Cricsheet, Manual Scorer) and ingestion health.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `provider_id` | `VARCHAR` | PRIMARY KEY | Unique identifier (e.g. `cricbuzz`, `cricsheet`) |
| `name` | `VARCHAR` | NOT NULL | Human-readable name |
| `feed_type` | `VARCHAR` | NOT NULL | Feed type: `live_api`, `historical_parquet`, `manual` |
| `base_url` | `VARCHAR` | NULLABLE | Endpoint root if applicable |
| `is_active` | `BOOLEAN` | DEFAULT TRUE | Active polling status |
| `rate_limit_per_min` | `INTEGER` | DEFAULT 30 | Polling rate ceiling |
| `created_at` | `TIMESTAMP` | DEFAULT CURRENT_TIMESTAMP | Registry timestamp |

### 3.2 `matches`
The central match entity supporting limited-overs and multi-day games.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `match_id` | `VARCHAR` | PRIMARY KEY | Unique match identifier |
| `provider_id` | `VARCHAR` | NOT NULL | Data source origin |
| `provider_match_id`| `VARCHAR` | NOT NULL | External feed match ID |
| `format` | `VARCHAR` | NOT NULL | `T20`, `ODI`, `TEST`, `FIRST_CLASS`, `THE_HUNDRED` |
| `match_type` | `VARCHAR` | NOT NULL | `INTERNATIONAL`, `DOMESTIC_LEAGUE`, `CLUB` |
| `status` | `VARCHAR` | NOT NULL | `UPCOMING`, `LIVE`, `COMPLETED`, `ABANDONED` |
| `match_title` | `VARCHAR` | NOT NULL | Full match description |
| `series_name` | `VARCHAR` | NULLABLE | Tournament or series title |
| `venue` | `VARCHAR` | NOT NULL | Stadium name |
| `city` | `VARCHAR` | NULLABLE | Host city |
| `country` | `VARCHAR` | NULLABLE | Host nation |
| `start_time` | `TIMESTAMP` | NULLABLE | Scheduled or actual start time |
| `end_time` | `TIMESTAMP` | NULLABLE | Match conclusion timestamp |
| `team_home_id` | `VARCHAR` | NOT NULL | Team 1 identifier |
| `team_away_id` | `VARCHAR` | NOT NULL | Team 2 identifier |
| `toss_winner_id` | `VARCHAR` | NULLABLE | Team that won the toss |
| `toss_decision` | `VARCHAR` | NULLABLE | `BAT` or `BOWL` |
| `winner_id` | `VARCHAR` | NULLABLE | Winning team ID |
| `margin_type` | `VARCHAR` | NULLABLE | `RUNS`, `WICKETS`, `TIE`, `DRAW`, `NO_RESULT` |
| `margin_value` | `INTEGER` | NULLABLE | Numerical margin |
| `target_runs` | `INTEGER` | NULLABLE | Target score for chasing team |
| `max_overs` | `INTEGER` | DEFAULT 20 | Maximum overs per innings (e.g. 20, 50, 400) |
| `current_innings` | `INTEGER` | DEFAULT 1 | Active innings (1-4) |
| `current_session` | `INTEGER` | DEFAULT 1 | Test match active session (1-3) |
| `current_day` | `INTEGER` | DEFAULT 1 | Test match active day (1-5) |
| `created_at` | `TIMESTAMP` | DEFAULT CURRENT_TIMESTAMP | Record creation time |
| `updated_at` | `TIMESTAMP` | DEFAULT CURRENT_TIMESTAMP | Last record update |

### 3.3 `teams` & `players`
Normalized master registries for teams and players with metadata.
- **`teams`**: `team_id` (PK), `name`, `short_name`, `country`, `logo_url`, `created_at`.
- **`players`**: `player_id` (PK), `name`, `full_name`, `team_id`, `batting_hand` (`RIGHT`, `LEFT`), `bowling_style` (`RIGHT_ARM_FAST`, `RIGHT_ARM_OFF_SPIN`, etc.), `role` (`BATTER`, `BOWLER`, `ALL_ROUNDER`, `WICKET_KEEPER`), `is_active`.

### 3.4 `innings`
Aggregated tracking per innings.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `innings_id` | `VARCHAR` | PRIMARY KEY | Composite: `{match_id}_{innings_number}` |
| `match_id` | `VARCHAR` | NOT NULL | Match reference |
| `innings_number` | `INTEGER` | NOT NULL | Innings sequence (1 to 4) |
| `batting_team_id` | `VARCHAR` | NOT NULL | Batting team ID |
| `bowling_team_id` | `VARCHAR` | NOT NULL | Bowling team ID |
| `runs` | `INTEGER` | DEFAULT 0 | Cumulative total runs |
| `wickets` | `INTEGER` | DEFAULT 0 | Total wickets fallen |
| `legal_balls` | `INTEGER` | DEFAULT 0 | Valid deliveries completed |
| `extras` | `INTEGER` | DEFAULT 0 | Cumulative extras |
| `wides` | `INTEGER` | DEFAULT 0 | Wide ball extras |
| `no_balls` | `INTEGER` | DEFAULT 0 | No-ball extras |
| `byes` | `INTEGER` | DEFAULT 0 | Bye extras |
| `leg_byes` | `INTEGER` | DEFAULT 0 | Leg-bye extras |
| `penalty_runs` | `INTEGER` | DEFAULT 0 | Penalty extras |
| `is_completed` | `BOOLEAN` | DEFAULT FALSE | Innings closure flag |
| `is_declared` | `BOOLEAN` | DEFAULT FALSE | Innings declared flag (Test) |

### 3.5 `deliveries`
The core atomic event table storing every delivery across all matches and formats.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | `VARCHAR` | PRIMARY KEY | Deterministic SHA-256 deduplication key |
| `match_id` | `VARCHAR` | NOT NULL | Match reference |
| `innings` | `INTEGER` | NOT NULL | Innings number (1-4) |
| `over` | `INTEGER` | NOT NULL | Completed overs (0-indexed) |
| `ball` | `INTEGER` | NOT NULL | Ball in current over (1-6+) |
| `ball_seq` | `INTEGER` | NOT NULL | Sequential delivery order in match |
| `is_legal` | `BOOLEAN` | DEFAULT TRUE | FALSE for wides and no-balls |
| `batter_id` | `VARCHAR` | NOT NULL | Striker player ID |
| `non_striker_id` | `VARCHAR` | NOT NULL | Non-striker player ID |
| `bowler_id` | `VARCHAR` | NOT NULL | Bowler player ID |
| `runs_batter` | `INTEGER` | DEFAULT 0 | Runs credited to batter |
| `runs_extras` | `INTEGER` | DEFAULT 0 | Extras conceded on ball |
| `runs_total` | `INTEGER` | DEFAULT 0 | Total runs scored on ball |
| `extra_type` | `VARCHAR` | NULLABLE | `WIDE`, `NO_BALL`, `BYE`, `LEG_BYE`, `PENALTY` |
| `is_wicket` | `BOOLEAN` | DEFAULT FALSE | Wicket indicator |
| `player_out_id` | `VARCHAR` | NULLABLE | Dismissed player ID |
| `dismissal_kind` | `VARCHAR` | NULLABLE | `CAUGHT`, `BOWLED`, `LBW`, `RUN_OUT`, etc. |
| `fielders_involved`| `VARCHAR` | NULLABLE | Comma-separated list of fielders |
| `current_score` | `INTEGER` | NOT NULL | Cumulative innings score after ball |
| `current_wickets`| `INTEGER` | NOT NULL | Cumulative innings wickets after ball |
| `current_run_rate`| `DOUBLE` | DEFAULT 0.0 | Current run rate (CRR) |
| `required_run_rate`| `DOUBLE` | NULLABLE | Required run rate (RRR) |
| `target_runs` | `INTEGER` | NULLABLE | Target for innings |
| `runs_required` | `INTEGER` | NULLABLE | Remaining runs needed to win |
| `balls_remaining`| `INTEGER` | NULLABLE | Remaining legal balls |
| `speed_kmh` | `DOUBLE` | NULLABLE | Measured or reported bowler velocity |
| `pitch_length` | `VARCHAR` | NULLABLE | `YORKER`, `FULL`, `GOOD`, `SHORT` |
| `pitch_line` | `VARCHAR` | NULLABLE | `OUTSIDE_OFF`, `STUMPS`, `DOWN_LEG` |
| `shot_zone` | `VARCHAR` | NULLABLE | Directional quadrant (e.g. `COVER`, `MID_WICKET`) |
| `shot_type` | `VARCHAR` | NULLABLE | `COVER_DRIVE`, `PULL`, `SWEEP`, etc. |
| `review_status` | `VARCHAR` | NULLABLE | `UPHELD`, `STRUCK_DOWN`, `UMPIRES_CALL` |
| `commentary` | `VARCHAR` | NULLABLE | Live textual commentary |
| `is_simulated` | `BOOLEAN` | DEFAULT FALSE | Flag indicating synthetic/simulated telemetry |
| `timestamp` | `TIMESTAMP` | NOT NULL | Ingestion timestamp |

### 3.6 Player Statistics & Live State Tracking
- **`batting_statistics`**: Records `runs`, `balls_faced`, `fours`, `sixes`, `strike_rate`, `dismissal_info`.
- **`bowling_statistics`**: Records `overs_bowled`, `legal_balls`, `maidens`, `runs_conceded`, `wickets`, `economy_rate`, `wides`, `no_balls`.

### 3.7 Intelligent Insights & Predictions
- **`match_events`**: Milestones (half-centuries, centuries, 5-wicket hauls, powerplay ends, DRS reviews).
- **`predictions`**: Historical log of calibrated model evaluations per ball:
  `prediction_id`, `match_id`, `innings`, `over`, `ball`, `model_type`, `model_version`, `home_win_prob`, `away_win_prob`, `draw_prob`, `projected_score`.
- **`analytics_snapshots`**: Periodic complete game state snapshots serialized to JSON for rapid dashboard hydration and AI analyst prompting.

---

## 4. Analytical Views

DuckDB precompiles three high-efficiency views:
1. **`v_match_summary`**: Joins `matches` with home and away `teams` and current match scores.
2. **`v_delivery_details`**: Denormalizes deliveries with player names, teams, and calculated run rates.
3. **`v_player_form`**: Aggregates batter runs, strike rates, bowler wickets, and economies over the most recent 5 and 10 matches.

---

## 5. Deduplication, Idempotency & Data Integrity

- **Deterministic SHA-256 Hashing**:
  Every delivery event computes an immutable `event_id`:
  $$\text{event\_id} = \text{SHA256}(f"{match\_id}:{innings}:{over}:{ball}:{extra\_type or ''}")$$
  Attempted re-ingestions of identical deliveries are ignored (`INSERT OR IGNORE`) or updated idempotently.
- **Non-Negative Constraints**:
  Deliveries cannot have negative runs or balls. Overs must remain between 0 and `max_overs`.
- **Honest Telemetry Flag**:
  Any delivery featuring simulated pitch location, bounce trajectory, or synthetic speed is tagged with `is_simulated = TRUE`.
