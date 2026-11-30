"""
PitchIQ Database Manager & Migration Engine
Manages DuckDB multi-format schema migrations and connection lifecycle.
Ensures full relational integrity across providers, matches, deliveries,
scorecards, events, and ML prediction snapshots.
"""

import os
import duckdb
from typing import Optional, Dict, Any, List

DUCKDB_PATH = os.path.join(os.path.dirname(__file__), "pitchiq.duckdb")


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


db_manager = DatabaseManager()
