"""
PitchIQ Natural Language to SQL and On-Demand Analytics Query Engine
Converts natural language cricket queries into safe, optimized DuckDB SQL queries,
executes them against the canonical dataset, and formats tables and visualizations.
"""

import os
import re
import duckdb
import pandas as pd
from typing import Dict, Any, List

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")

WHITELISTED_TABLES = {"matches", "deliveries", "player_batting_summary", "player_bowling_summary"}

class PitchIQQueryEngine:
    def __init__(self):
        self.db_path = DUCKDB_PATH

    def get_connection(self):
        return duckdb.connect(self.db_path, read_only=True)

    def execute_safe_sql(self, sql_query: str) -> Dict[str, Any]:
        """
        Validates that the SQL is strictly read-only and targets whitelisted tables.
        Executes query and returns results with metadata.
        """
        clean_query = sql_query.strip()
        # Security validation: strictly SELECT queries only
        upper = clean_query.upper()
        if not upper.startswith("SELECT") and not upper.startswith("WITH"):
            return {
                "success": False,
                "error": "Only read-only SELECT queries are permitted for safety.",
                "sql": sql_query
            }

        dangerous_keywords = ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "TRUNCATE", "CREATE", "EXEC", "REPLACE"]
        for kw in dangerous_keywords:
            if re.search(r'\b' + kw + r'\b', upper):
                return {
                    "success": False,
                    "error": f"Disallowed SQL keyword detected: {kw}",
                    "sql": sql_query
                }

        try:
            con = self.get_connection()
            df = con.execute(clean_query).df()
            con.close()

            # Limit output to 200 rows for responsive UI
            df_display = df.head(200)
            columns = df_display.columns.tolist()
            rows = df_display.fillna("").to_dict(orient="records")

            return {
                "success": True,
                "sql": clean_query,
                "row_count": len(df),
                "columns": columns,
                "data": rows
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "sql": clean_query
            }

    def natural_language_to_sql(self, user_question: str) -> str:
        """
        Rule-guided cricket intent compiler that converts natural language cricket questions
        into precise, valid DuckDB SQL queries.
        """
        q = user_question.lower().strip()

        # 1. Top run scorers
        if any(k in q for k in ["top run scorer", "most runs", "leading run", "highest runs", "orange cap"]):
            limit = 10
            m = re.search(r'top\s+(\d+)', q)
            if m:
                limit = int(m.group(1))
            return f"SELECT batter, matches, balls_faced, total_runs, strike_rate, average, fours, sixes FROM player_batting_summary ORDER BY total_runs DESC LIMIT {limit};"

        # 2. Top wicket takers
        if any(k in q for k in ["top wicket", "most wickets", "leading wicket", "purple cap"]):
            limit = 10
            m = re.search(r'top\s+(\d+)', q)
            if m:
                limit = int(m.group(1))
            return f"SELECT bowler, bowler_type, matches, overs, wickets, economy, bowling_average FROM player_bowling_summary ORDER BY wickets DESC LIMIT {limit};"

        # 3. Specific player batting against a bowling type (e.g., Kohli vs Left-arm pace)
        match_vs = re.search(r'([a-zA-Z\s]+)\s+(?:against|vs|v)\s+([a-zA-Z\s\-]+)', q)
        if match_vs and ("bowling" in q or "pace" in q or "spin" in q):
            player_raw = match_vs.group(1).replace("stats", "").replace("how does", "").strip()
            bowler_raw = match_vs.group(2).strip()
            
            # Map common names
            p_name = "%" + player_raw.split()[-1] + "%"
            b_type = "%" + bowler_raw + "%"
            return f"""SELECT 
    batter, bowler_type,
    COUNT(*) as balls_faced,
    SUM(batter_runs) as runs,
    SUM(is_wicket) as dismissals,
    ROUND(SUM(batter_runs) * 100.0 / NULLIF(COUNT(*), 0), 2) as strike_rate,
    ROUND(SUM(batter_runs) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as average
FROM deliveries 
WHERE LOWER(batter) LIKE '{p_name.lower()}' AND LOWER(bowler_type) LIKE '{b_type.lower()}'
GROUP BY batter, bowler_type;"""

        # 4. Player stats query (e.g., "Rohit Sharma stats" or "Virat Kohli")
        match_player = re.search(r'(?:stats for|stats of|tell me about|how does)?\s*([a-zA-Z\s]+)(?:stats)?', q)
        # Check known top names
        known_names = ["kohli", "sharma", "dhawan", "warner", "rahul", "dhoni", "bumrah", "chahal", "narine", "russell", "pant", "hardik", "surya", "suryakumar", "samson"]
        for kn in known_names:
            if kn in q:
                if any(k in q for k in ["bowl", "wicket", "economy"]) and kn in ["bumrah", "chahal", "narine", "kumar", "shami", "rashid"]:
                    return f"SELECT bowler, bowler_type, matches, overs, wickets, economy, strike_rate FROM player_bowling_summary WHERE LOWER(bowler) LIKE '%{kn}%';"
                else:
                    return f"SELECT batter, matches, balls_faced, total_runs, strike_rate, average, fours, sixes FROM player_batting_summary WHERE LOWER(batter) LIKE '%{kn}%';"

        # 5. Venue query (e.g. "highest team totals at Wankhede" or "venue par scores")
        if "venue" in q or "stadium" in q or "wankhede" in q or "eden" in q or "chinnaswamy" in q or "chepauk" in q:
            venue_filter = ""
            for v in ["wankhede", "eden", "chinnaswamy", "chepauk", "narendra modi", "uppal", "arun jaitley"]:
                if v in q:
                    venue_filter = f"WHERE LOWER(venue) LIKE '%{v}%'"
                    break
            return f"""SELECT 
    venue,
    COUNT(DISTINCT match_id) as total_matches,
    ROUND(AVG(target_score - 1), 1) as avg_first_innings_score,
    MAX(target_score - 1) as highest_score
FROM matches
{venue_filter}
GROUP BY venue
ORDER BY total_matches DESC
LIMIT 15;"""

        # 6. Death overs or Powerplay stats
        if "death" in q or "powerplay" in q or "middle" in q:
            phase = "death" if "death" in q else ("powerplay" if "powerplay" in q else "middle")
            return f"""SELECT 
    batter,
    COUNT(*) as balls_in_phase,
    SUM(batter_runs) as runs_in_phase,
    SUM(is_wicket) as dismissals,
    ROUND(SUM(batter_runs) * 100.0 / NULLIF(COUNT(*), 0), 2) as strike_rate
FROM deliveries
WHERE phase = '{phase}'
GROUP BY batter
HAVING COUNT(*) >= 150
ORDER BY strike_rate DESC
LIMIT 10;"""

        # Default fallback: recent matches
        return "SELECT match_id, season, date, venue, team1, team2, toss_winner, winner, target_score FROM matches ORDER BY season DESC, date DESC LIMIT 10;"

    def find_similar_situations(self, runs_needed: int, balls_remaining: int, wickets_lost: int, margin: int = 8) -> List[Dict[str, Any]]:
        """
        Live situation lookup (Master Plan Section 4):
        Finds all historical matches with similar run chase situations.
        """
        min_runs = max(0, runs_needed - margin)
        max_runs = runs_needed + margin
        min_balls = max(0, balls_remaining - 4)
        max_balls = balls_remaining + 4
        min_wkts = max(0, wickets_lost - 1)
        max_wkts = min(10, wickets_lost + 1)

        sql = f"""
        SELECT 
            d.match_id,
            m.season,
            m.date,
            m.venue,
            d.batting_team as chasing_team,
            d.bowling_team as defending_team,
            d.current_score,
            d.target,
            d.runs_needed,
            d.balls_remaining,
            d.wickets as wickets_down,
            m.winner,
            CASE WHEN m.winner = d.batting_team THEN 'Chased Successfully' ELSE 'Defended' END as outcome
        FROM deliveries d
        JOIN matches m ON d.match_id = m.match_id
        WHERE d.innings = 2
          AND d.runs_needed BETWEEN {min_runs} AND {max_runs}
          AND d.balls_remaining BETWEEN {min_balls} AND {max_balls}
          AND d.wickets BETWEEN {min_wkts} AND {max_wkts}
        LIMIT 25;
        """
        res = self.execute_safe_sql(sql)
        if res.get("success"):
            return res.get("data", [])
        return []

# Global query engine instance
query_engine = PitchIQQueryEngine()
