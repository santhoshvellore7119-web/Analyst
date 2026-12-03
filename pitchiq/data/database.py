"""
PitchIQ Database Manager & Migration Engine
Manages DuckDB multi-format schema migrations and connection lifecycle.
Ensures full relational integrity across providers, matches, deliveries,
scorecards, events, and ML prediction snapshots.
"""

import os
import time
import duckdb
from typing import Optional, Dict, Any, List

DUCKDB_PATH = os.path.join(os.path.dirname(__file__), "pitchiq.duckdb")


def has_historical_dataset(db_path: str = DUCKDB_PATH) -> bool:
    """Returns True only if DuckDB exists and is populated with Cricsheet match data."""
    if not os.path.exists(db_path):
        return False
    con = None
    try:
        con = duckdb.connect(db_path, read_only=True)
        cnt = con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        return int(cnt) > 0
    except Exception:
        return False
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass


class DatabaseManager:
    """Manages DuckDB connections, transactions, and schema migrations."""

    def __init__(self, db_path: str = DUCKDB_PATH):
        self.db_path = db_path

    def get_read_connection(self) -> duckdb.DuckDBPyConnection:
        """Returns a strict read-only connection."""
        if not os.path.exists(self.db_path):
            # If DB doesn't exist, initialize schema first
            self.init_database()
        return duckdb.connect(self.db_path, read_only=True)

    def get_write_connection(self) -> duckdb.DuckDBPyConnection:
        """Returns a read-write connection for ingestion and migrations."""
        return duckdb.connect(self.db_path, read_only=False)

    def init_database(self) -> None:
        """Applies complete multi-format relational schema migrations."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        con = self.get_write_connection()
        try:
            # 1. Providers Table
            con.execute("""
                CREATE TABLE IF NOT EXISTS providers (
                    provider_id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL,
                    base_url VARCHAR,
                    auth_type VARCHAR DEFAULT 'API_KEY',
                    is_active BOOLEAN DEFAULT TRUE,
                    rate_limit_per_min INTEGER DEFAULT 60,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Default provider records
            con.execute("""
                INSERT OR IGNORE INTO providers (provider_id, name, base_url, is_active)
                VALUES 
                    ('MANUAL', 'PitchIQ Manual Scorer', NULL, TRUE),
                    ('REPLAY', 'Historical Replay Engine', NULL, TRUE),
                    ('CRICSHEET', 'Cricsheet Open Data', 'https://cricsheet.org', TRUE),
                    ('CRICDATA', 'CricketData.org Live API', 'https://api.cricapi.com/v1', FALSE),
                    ('SPORTMONKS', 'Sportmonks Cricket API', 'https://cricket.sportmonks.com/api/v2.0', FALSE);
            """)

            # 2. Teams Table
            con.execute("""
                CREATE TABLE IF NOT EXISTS teams (
                    team_id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL UNIQUE,
                    short_name VARCHAR,
                    country VARCHAR,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 3. Players Table
            con.execute("""
                CREATE TABLE IF NOT EXISTS players (
                    player_id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL,
                    normalized_name VARCHAR NOT NULL,
                    batting_style VARCHAR DEFAULT 'Right-hand bat',
                    bowling_style VARCHAR DEFAULT 'Right-arm medium',
                    playing_role VARCHAR DEFAULT 'Player',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 4. Matches Table
            con.execute("""
                CREATE TABLE IF NOT EXISTS matches (
                    match_id VARCHAR PRIMARY KEY,
                    provider VARCHAR DEFAULT 'CRICSHEET',
                    provider_match_id VARCHAR,
                    format VARCHAR DEFAULT 'T20',
                    competition VARCHAR DEFAULT 'IPL',
                    series_name VARCHAR,
                    season BIGINT DEFAULT 2024,
                    date VARCHAR NOT NULL,
                    venue VARCHAR NOT NULL,
                    city VARCHAR,
                    team1 VARCHAR NOT NULL,
                    team2 VARCHAR NOT NULL,
                    toss_winner VARCHAR,
                    toss_decision VARCHAR,
                    winner VARCHAR,
                    player_of_match VARCHAR,
                    target_score BIGINT DEFAULT 0,
                    match_status VARCHAR DEFAULT 'COMPLETED',
                    dls_applied BOOLEAN DEFAULT FALSE,
                    revised_target BIGINT,
                    revised_overs DOUBLE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 5. Innings Table
            con.execute("""
                CREATE TABLE IF NOT EXISTS innings (
                    innings_id VARCHAR PRIMARY KEY,
                    match_id VARCHAR NOT NULL,
                    innings_num INTEGER NOT NULL,
                    batting_team VARCHAR NOT NULL,
                    bowling_team VARCHAR NOT NULL,
                    total_runs BIGINT DEFAULT 0,
                    wickets INTEGER DEFAULT 0,
                    overs_completed DOUBLE DEFAULT 0.0,
                    legal_balls INTEGER DEFAULT 0,
                    target BIGINT DEFAULT 0,
                    is_completed BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 6. Deliveries Table
            con.execute("""
                CREATE TABLE IF NOT EXISTS deliveries (
                    event_id VARCHAR PRIMARY KEY,
                    match_id VARCHAR NOT NULL,
                    provider VARCHAR DEFAULT 'CRICSHEET',
                    provider_event_id VARCHAR,
                    format VARCHAR DEFAULT 'T20',
                    season BIGINT,
                    date VARCHAR,
                    venue VARCHAR,
                    innings BIGINT NOT NULL,
                    over BIGINT NOT NULL,
                    ball BIGINT NOT NULL,
                    ball_seq BIGINT DEFAULT 0,
                    phase VARCHAR DEFAULT 'middle',
                    batting_team VARCHAR NOT NULL,
                    bowling_team VARCHAR NOT NULL,
                    batter VARCHAR NOT NULL,
                    bowler VARCHAR NOT NULL,
                    non_striker VARCHAR,
                    batter_hand VARCHAR DEFAULT 'RHB',
                    bowler_type VARCHAR DEFAULT 'Right-arm Pace',
                    current_score BIGINT DEFAULT 0,
                    wickets BIGINT DEFAULT 0,
                    balls_bowled BIGINT DEFAULT 0,
                    balls_remaining BIGINT DEFAULT 120,
                    crr DOUBLE DEFAULT 0.0,
                    target BIGINT DEFAULT 0,
                    runs_needed BIGINT DEFAULT 0,
                    rrr DOUBLE DEFAULT 0.0,
                    batter_runs BIGINT DEFAULT 0,
                    extra_runs BIGINT DEFAULT 0,
                    total_runs BIGINT DEFAULT 0,
                    extra_type VARCHAR DEFAULT '',
                    is_wicket BIGINT DEFAULT 0,
                    wicket_kind VARCHAR DEFAULT '',
                    dismissed_player VARCHAR DEFAULT '',
                    speed_kmh DOUBLE,
                    shot_type VARCHAR,
                    shot_zone VARCHAR,
                    pitch_line VARCHAR,
                    pitch_length VARCHAR,
                    commentary VARCHAR,
                    outcome_class BIGINT DEFAULT 0,
                    timestamp DOUBLE DEFAULT 0.0
                );
            """)

            # 7. Batting Statistics (Scorecards)
            con.execute("""
                CREATE TABLE IF NOT EXISTS batting_statistics (
                    stat_id VARCHAR PRIMARY KEY,
                    match_id VARCHAR NOT NULL,
                    innings INTEGER NOT NULL,
                    batter VARCHAR NOT NULL,
                    runs INTEGER DEFAULT 0,
                    balls INTEGER DEFAULT 0,
                    fours INTEGER DEFAULT 0,
                    sixes INTEGER DEFAULT 0,
                    dots INTEGER DEFAULT 0,
                    strike_rate DOUBLE DEFAULT 0.0,
                    is_out BOOLEAN DEFAULT FALSE,
                    dismissal_kind VARCHAR,
                    bowler VARCHAR
                );
            """)

            # 8. Bowling Statistics (Scorecards)
            con.execute("""
                CREATE TABLE IF NOT EXISTS bowling_statistics (
                    stat_id VARCHAR PRIMARY KEY,
                    match_id VARCHAR NOT NULL,
                    innings INTEGER NOT NULL,
                    bowler VARCHAR NOT NULL,
                    overs DOUBLE DEFAULT 0.0,
                    maidens INTEGER DEFAULT 0,
                    runs_conceded INTEGER DEFAULT 0,
                    wickets INTEGER DEFAULT 0,
                    economy DOUBLE DEFAULT 0.0,
                    dots INTEGER DEFAULT 0,
                    wides INTEGER DEFAULT 0,
                    noballs INTEGER DEFAULT 0
                );
            """)

            # 9. Match Events (Audit Log & Replay Stream)
            con.execute("""
                CREATE TABLE IF NOT EXISTS match_events (
                    event_id VARCHAR PRIMARY KEY,
                    match_id VARCHAR NOT NULL,
                    timestamp DOUBLE NOT NULL,
                    event_type VARCHAR NOT NULL,
                    payload_json VARCHAR NOT NULL
                );
            """)

            # 10. Model Predictions Audit Table
            con.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id VARCHAR PRIMARY KEY,
                    match_id VARCHAR NOT NULL,
                    innings INTEGER NOT NULL,
                    over INTEGER NOT NULL,
                    ball INTEGER NOT NULL,
                    timestamp DOUBLE NOT NULL,
                    model_version VARCHAR NOT NULL,
                    outcome_probs_json VARCHAR NOT NULL,
                    win_probability DOUBLE NOT NULL,
                    projected_score_p50 INTEGER NOT NULL,
                    projected_score_p10 INTEGER NOT NULL,
                    projected_score_p90 INTEGER NOT NULL,
                    pressure_index INTEGER NOT NULL
                );
            """)

            # 11. Analytics Snapshots
            con.execute("""
                CREATE TABLE IF NOT EXISTS analytics_snapshots (
                    snapshot_id VARCHAR PRIMARY KEY,
                    match_id VARCHAR NOT NULL,
                    timestamp DOUBLE NOT NULL,
                    over INTEGER NOT NULL,
                    ball INTEGER NOT NULL,
                    score INTEGER NOT NULL,
                    wickets INTEGER NOT NULL,
                    crr DOUBLE NOT NULL,
                    rrr DOUBLE NOT NULL,
                    momentum DOUBLE NOT NULL,
                    collapse_risk DOUBLE NOT NULL
                );
            """)

            # Run column migrations on pre-existing tables if needed
            for col in [
                "format VARCHAR DEFAULT 'T20'",
                "event_id VARCHAR",
                "speed_kmh DOUBLE",
                "extra_type VARCHAR",
                "provider VARCHAR",
                "timestamp DOUBLE"
            ]:
                try:
                    con.execute(f"ALTER TABLE deliveries ADD COLUMN IF NOT EXISTS {col}")
                except Exception:
                    pass

            # High-speed analytical views
            con.execute("""
                CREATE OR REPLACE VIEW player_batting_summary AS
                SELECT 
                    batter,
                    COUNT(DISTINCT match_id) as matches,
                    SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) as balls_faced,
                    SUM(batter_runs) as total_runs,
                    ROUND(SUM(batter_runs) * 100.0 / NULLIF(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END), 0), 2) as strike_rate,
                    SUM(is_wicket) as dismissals,
                    ROUND(SUM(batter_runs) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as average,
                    SUM(CASE WHEN batter_runs = 4 THEN 1 ELSE 0 END) as fours,
                    SUM(CASE WHEN batter_runs >= 6 THEN 1 ELSE 0 END) as sixes
                FROM deliveries
                GROUP BY batter;
            """)

            con.execute("""
                CREATE OR REPLACE VIEW player_bowling_summary AS
                SELECT 
                    bowler,
                    bowler_type,
                    COUNT(DISTINCT match_id) as matches,
                    SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) as legal_balls,
                    ROUND(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) / 6.0, 1) as overs,
                    SUM(total_runs) as runs_conceded,
                    SUM(is_wicket) as wickets,
                    ROUND(SUM(total_runs) * 6.0 / NULLIF(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END), 0), 2) as economy,
                    ROUND(SUM(total_runs) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as bowling_average,
                    ROUND(SUM(CASE WHEN outcome_class != 8 THEN 1 ELSE 0 END) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as strike_rate
                FROM deliveries
                GROUP BY bowler, bowler_type;
            """)

            con.execute("""
                CREATE OR REPLACE VIEW v_match_summary AS
                SELECT 
                    m.match_id,
                    m.format,
                    m.match_status,
                    m.venue,
                    m.team1,
                    m.team2,
                    m.winner,
                    COUNT(d.event_id) as total_deliveries
                FROM matches m
                LEFT JOIN deliveries d ON m.match_id = d.match_id
                GROUP BY m.match_id, m.format, m.match_status, m.venue, m.team1, m.team2, m.winner;
            """)

            con.execute("""
                CREATE OR REPLACE VIEW v_delivery_details AS
                SELECT 
                    d.*,
                    m.venue,
                    m.format as match_format
                FROM deliveries d
                LEFT JOIN matches m ON d.match_id = m.match_id;
            """)

            con.execute("""
                CREATE OR REPLACE VIEW v_player_form AS
                SELECT * FROM player_batting_summary;
            """)

        finally:
            con.close()

    def insert_delivery(self, delivery: Any) -> bool:
        """Persists a canonical delivery into DuckDB idempotently against actual table schema."""
        con = self.get_write_connection()
        try:
            is_wicket = getattr(delivery, "is_wicket", False)
            extra_type = getattr(delivery, "extra_type", "") or ""
            runs_batter = getattr(delivery, "runs_batter", 0)

            if is_wicket:
                outcome_class = 7
            elif "wide" in extra_type.lower() or "noball" in extra_type.lower():
                outcome_class = 8
            elif runs_batter in [0, 1, 2, 3, 4, 5, 6]:
                outcome_class = runs_batter
            else:
                outcome_class = 0

            event_id_val = getattr(delivery, "event_id", None) or f"{delivery.match_id}_{delivery.innings}_{delivery.over}_{delivery.ball}"
            
            # Check for existing delivery
            existing = con.execute("SELECT 1 FROM deliveries WHERE event_id = ?", [event_id_val]).fetchone()
            if existing:
                return True

            cols = [c[0] for c in con.execute("DESCRIBE deliveries").fetchall()]
            data_dict = {
                "event_id": event_id_val,
                "match_id": str(delivery.match_id),
                "provider": str(getattr(delivery, "provider", "MANUAL")),
                "format": str(getattr(delivery, "format", "T20")),
                "season": int(getattr(delivery, "season", 2026)),
                "date": str(getattr(delivery, "date", time.strftime("%Y-%m-%d"))),
                "venue": str(getattr(delivery, "venue", "Unknown Venue")),
                "innings": int(delivery.innings),
                "over": int(delivery.over),
                "ball": int(delivery.ball),
                "phase": str(getattr(delivery, "phase", "middle") or "middle"),
                "batting_team": "Team 1",
                "bowling_team": "Team 2",
                "batter": str(delivery.batter),
                "bowler": str(delivery.bowler),
                "non_striker": str(getattr(delivery, "non_striker", "Non-Striker")),
                "batter_hand": str(getattr(delivery, "batter_hand", "RHB")),
                "bowler_type": str(getattr(delivery, "bowler_type", "Right-arm Pace")),
                "current_score": int(getattr(delivery, "current_score", 0)),
                "wickets": int(getattr(delivery, "wickets", 0)),
                "balls_remaining": int(getattr(delivery, "balls_remaining", 120)),
                "crr": float(getattr(delivery, "crr", 0.0)),
                "target": int(getattr(delivery, "target", 0)),
                "runs_needed": int(getattr(delivery, "runs_needed", 0)),
                "rrr": float(getattr(delivery, "rrr", 0.0)),
                "batter_runs": int(runs_batter),
                "extra_runs": int(getattr(delivery, "runs_extras", 0)),
                "total_runs": int(getattr(delivery, "total_runs", runs_batter)),
                "extra_type": str(extra_type),
                "is_wicket": 1 if is_wicket else 0,
                "wicket_kind": str(getattr(delivery, "wicket_kind", "") or ""),
                "dismissed_player": str(getattr(delivery, "dismissed_player", "") or ""),
                "speed_kmh": getattr(delivery, "speed_kmh", None),
                "outcome_class": int(outcome_class),
                "timestamp": float(getattr(delivery, "timestamp", time.time()))
            }

            insert_cols = [c for c in cols if c in data_dict]
            placeholders = ", ".join(["?"] * len(insert_cols))
            col_names = ", ".join(insert_cols)
            vals = [data_dict[c] for c in insert_cols]

            con.execute(f"INSERT INTO deliveries ({col_names}) VALUES ({placeholders})", vals)
            return True
        except Exception as e:
            return False
        finally:
            con.close()

    def upsert_match(self, match: Any) -> bool:
        """Inserts or updates match metadata in DuckDB."""
        con = self.get_write_connection()
        try:
            con.execute("""
                INSERT OR REPLACE INTO matches (
                    match_id, provider, provider_match_id, format,
                    competition, series_name, season, date,
                    venue, city, team1, team2, toss_winner, toss_decision,
                    winner, match_status, target_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, [
                match.match_id,
                getattr(match, "provider", "MANUAL"),
                getattr(match, "provider_match_id", None),
                getattr(match, "format", "T20"),
                getattr(match, "competition", "Cricket Match"),
                getattr(match, "series_name", None),
                getattr(match, "season", 2024),
                getattr(match, "date", "2024-05-01"),
                getattr(match, "venue", "Stadium"),
                getattr(match, "city", None),
                getattr(match, "team1", "Team 1"),
                getattr(match, "team2", "Team 2"),
                getattr(match, "toss_winner", ""),
                getattr(match, "toss_decision", "bat"),
                getattr(match, "winner", ""),
                getattr(match, "match_status", "LIVE"),
                getattr(match, "target_score", 0) or 0
            ])
            return True
        except Exception as e:
            print(f"DuckDB upsert_match error: {e}")
            return False
        finally:
            con.close()


db_manager = DatabaseManager()
