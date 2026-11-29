"""
PitchIQ Historical Match Research Engine
Provides fast, deep analytical queries across all 1,240+ historical matches in DuckDB:
scorecards, over-by-over worm comparisons, phase breakdowns, and turning points.
"""

import os
import duckdb
from typing import Dict, Any, List, Optional

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")

class ResearchEngine:
    def __init__(self, db_path: str = DUCKDB_PATH):
        self.db_path = db_path

    def get_connection(self):
        return duckdb.connect(self.db_path, read_only=True)

    def get_filter_options(self) -> Dict[str, Any]:
        """Returns unique seasons, teams, and venues for filter dropdowns."""
        con = self.get_connection()
        try:
            seasons = [r[0] for r in con.execute("SELECT DISTINCT season FROM matches ORDER BY season DESC").fetchall()]
            teams = [r[0] for r in con.execute("""
                SELECT DISTINCT team FROM (
                    SELECT team1 as team FROM matches
                    UNION
                    SELECT team2 as team FROM matches
                ) WHERE team IS NOT NULL ORDER BY team ASC
            """).fetchall()]
            venues = [r[0] for r in con.execute("SELECT DISTINCT venue FROM matches WHERE venue IS NOT NULL ORDER BY venue ASC").fetchall()]
            total_matches = con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
            return {
                "seasons": seasons,
                "teams": teams,
                "venues": venues,
                "total_matches": total_matches
            }
        finally:
            con.close()

    def list_matches(
        self,
        season: Optional[int] = None,
        team: Optional[str] = None,
        venue: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 50,
        offset: int = 0
    ) -> Dict[str, Any]:
        """Filters and returns matches from DuckDB with pagination."""
        con = self.get_connection()
        try:
            where_clauses = ["1=1"]
            params = []

            if season:
                where_clauses.append("season = ?")
                params.append(season)

            if team:
                where_clauses.append("(team1 = ? OR team2 = ?)")
                params.extend([team, team])

            if venue:
                where_clauses.append("venue = ?")
                params.append(venue)

            if search:
                where_clauses.append("(LOWER(team1) LIKE ? OR LOWER(team2) LIKE ? OR LOWER(venue) LIKE ? OR LOWER(player_of_match) LIKE ?)")
                q = f"%{search.lower()}%"
                params.extend([q, q, q, q])

            where_sql = " AND ".join(where_clauses)

            # Get total count
            count_sql = f"SELECT COUNT(*) FROM matches WHERE {where_sql}"
            total = con.execute(count_sql, params).fetchone()[0]

            # Fetch paginated rows with innings scores summary
            query_sql = f"""
                SELECT 
                    m.match_id, m.season, m.date, m.venue, m.city,
                    m.team1, m.team2, m.toss_winner, m.toss_decision,
                    m.winner, m.player_of_match, m.target_score,
                    (SELECT COALESCE(MAX(current_score), 0) FROM deliveries d WHERE d.match_id = m.match_id AND d.innings = 1) as inn1_runs,
                    (SELECT COALESCE(MAX(wickets), 0) FROM deliveries d WHERE d.match_id = m.match_id AND d.innings = 1) as inn1_wickets,
                    (SELECT COALESCE(MAX(over) + 1, 0) FROM deliveries d WHERE d.match_id = m.match_id AND d.innings = 1) as inn1_overs,
                    (SELECT COALESCE(MAX(current_score), 0) FROM deliveries d WHERE d.match_id = m.match_id AND d.innings = 2) as inn2_runs,
                    (SELECT COALESCE(MAX(wickets), 0) FROM deliveries d WHERE d.match_id = m.match_id AND d.innings = 2) as inn2_wickets,
                    (SELECT COALESCE(MAX(over) + 1, 0) FROM deliveries d WHERE d.match_id = m.match_id AND d.innings = 2) as inn2_overs
                FROM matches m
                WHERE {where_sql}
                ORDER BY m.season DESC, m.date DESC
                LIMIT ? OFFSET ?
            """
            exec_params = list(params) + [limit, offset]
            df = con.execute(query_sql, exec_params).df()
            matches = df.to_dict(orient="records")

            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "matches": matches
            }
        finally:
            con.close()

    def get_match_details(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Returns comprehensive dossier for a specific match: scorecards, worm, and phase breakdowns."""
        con = self.get_connection()
        try:
            m_res = con.execute("SELECT * FROM matches WHERE match_id = ?", [match_id]).df()
            if m_res.empty:
                return None
            match_info = m_res.to_dict(orient="records")[0]

            # Innings 1 Batting Scorecard
            bat1 = con.execute("""
                SELECT 
                    batter,
                    COUNT(CASE WHEN outcome_class != 8 THEN 1 END) as balls,
                    SUM(batter_runs) as runs,
                    SUM(CASE WHEN batter_runs = 4 THEN 1 ELSE 0 END) as fours,
                    SUM(CASE WHEN batter_runs >= 6 THEN 1 ELSE 0 END) as sixes,
                    ROUND(SUM(batter_runs) * 100.0 / NULLIF(COUNT(CASE WHEN outcome_class != 8 THEN 1 END), 0), 2) as strike_rate,
                    COALESCE(MAX(CASE WHEN is_wicket = 1 AND (dismissed_player = batter OR dismissed_player IS NULL OR dismissed_player = '') THEN COALESCE(wicket_kind, 'out') END), 'not out') as dismissal
                FROM deliveries
                WHERE match_id = ? AND innings = 1
                GROUP BY batter
                ORDER BY MIN(over * 6 + ball) ASC
            """, [match_id]).df().to_dict(orient="records")

            # Innings 1 Bowling Scorecard
            bowl1 = con.execute("""
                SELECT 
                    bowler,
                    COUNT(CASE WHEN outcome_class != 8 THEN 1 END) as balls,
                    CONCAT(CAST(CAST(COUNT(CASE WHEN outcome_class != 8 THEN 1 END) / 6 AS INT) AS VARCHAR), '.', CAST(COUNT(CASE WHEN outcome_class != 8 THEN 1 END) % 6 AS VARCHAR)) as overs,
                    SUM(total_runs) as runs,
                    SUM(is_wicket) as wickets,
                    SUM(CASE WHEN total_runs = 0 AND outcome_class != 8 THEN 1 ELSE 0 END) as dots,
                    ROUND(SUM(total_runs) * 6.0 / NULLIF(COUNT(CASE WHEN outcome_class != 8 THEN 1 END), 0), 2) as economy
                FROM deliveries
                WHERE match_id = ? AND innings = 1
                GROUP BY bowler
                ORDER BY MIN(over * 6 + ball) ASC
            """, [match_id]).df().to_dict(orient="records")

            # Innings 2 Batting Scorecard
            bat2 = con.execute("""
                SELECT 
                    batter,
                    COUNT(CASE WHEN outcome_class != 8 THEN 1 END) as balls,
                    SUM(batter_runs) as runs,
                    SUM(CASE WHEN batter_runs = 4 THEN 1 ELSE 0 END) as fours,
                    SUM(CASE WHEN batter_runs >= 6 THEN 1 ELSE 0 END) as sixes,
                    ROUND(SUM(batter_runs) * 100.0 / NULLIF(COUNT(CASE WHEN outcome_class != 8 THEN 1 END), 0), 2) as strike_rate,
                    COALESCE(MAX(CASE WHEN is_wicket = 1 AND (dismissed_player = batter OR dismissed_player IS NULL OR dismissed_player = '') THEN COALESCE(wicket_kind, 'out') END), 'not out') as dismissal
                FROM deliveries
                WHERE match_id = ? AND innings = 2
                GROUP BY batter
                ORDER BY MIN(over * 6 + ball) ASC
            """, [match_id]).df().to_dict(orient="records")

            # Innings 2 Bowling Scorecard
            bowl2 = con.execute("""
                SELECT 
                    bowler,
                    COUNT(CASE WHEN outcome_class != 8 THEN 1 END) as balls,
                    CONCAT(CAST(CAST(COUNT(CASE WHEN outcome_class != 8 THEN 1 END) / 6 AS INT) AS VARCHAR), '.', CAST(COUNT(CASE WHEN outcome_class != 8 THEN 1 END) % 6 AS VARCHAR)) as overs,
                    SUM(total_runs) as runs,
                    SUM(is_wicket) as wickets,
                    SUM(CASE WHEN total_runs = 0 AND outcome_class != 8 THEN 1 ELSE 0 END) as dots,
                    ROUND(SUM(total_runs) * 6.0 / NULLIF(COUNT(CASE WHEN outcome_class != 8 THEN 1 END), 0), 2) as economy
                FROM deliveries
                WHERE match_id = ? AND innings = 2
                GROUP BY bowler
                ORDER BY MIN(over * 6 + ball) ASC
            """, [match_id]).df().to_dict(orient="records")

            # Over-by-Over Worm Timeline
            worm = con.execute("""
                SELECT 
                    innings,
                    over + 1 as over_num,
                    MAX(current_score) as cumulative_score,
                    MAX(wickets) as cumulative_wickets,
                    SUM(total_runs) as over_runs
                FROM deliveries
                WHERE match_id = ?
                GROUP BY innings, over
                ORDER BY innings ASC, over ASC
            """, [match_id]).df().to_dict(orient="records")

            # Phase Breakdown (Powerplay 1-6, Middle 7-15, Death 16-20)
            phases = con.execute("""
                SELECT 
                    innings,
                    CASE 
                        WHEN over < 6 THEN 'Powerplay (1-6)'
                        WHEN over < 15 THEN 'Middle (7-15)'
                        ELSE 'Death (16-20)'
                    END as phase_name,
                    SUM(total_runs) as runs,
                    SUM(is_wicket) as wickets,
                    COUNT(CASE WHEN outcome_class != 8 THEN 1 END) as legal_balls,
                    SUM(CASE WHEN batter_runs >= 4 THEN 1 ELSE 0 END) as boundaries,
                    ROUND(SUM(total_runs) * 6.0 / NULLIF(COUNT(CASE WHEN outcome_class != 8 THEN 1 END), 0), 2) as run_rate
                FROM deliveries
                WHERE match_id = ?
                GROUP BY innings, phase_name
                ORDER BY innings ASC
            """, [match_id]).df().to_dict(orient="records")

            # High-Impact Turning Points (Wickets or big overs)
            turning_points = con.execute("""
                SELECT 
                    innings, over + 1 as over_num, ball,
                    batting_team, batter, bowler, batter_runs, extra_runs, total_runs,
                    is_wicket, wicket_kind, dismissed_player, current_score, wickets
                FROM deliveries
                WHERE match_id = ? AND (is_wicket = 1 OR batter_runs = 6 OR batter_runs = 4)
                ORDER BY innings ASC, over ASC, ball ASC
                LIMIT 15
            """, [match_id]).df().to_dict(orient="records")

            return {
                "match_info": match_info,
                "innings1": {
                    "batting": bat1,
                    "bowling": bowl1
                },
                "innings2": {
                    "batting": bat2,
                    "bowling": bowl2
                },
                "worm": worm,
                "phases": phases,
                "turning_points": turning_points
            }
        finally:
            con.close()

research_engine = ResearchEngine()
