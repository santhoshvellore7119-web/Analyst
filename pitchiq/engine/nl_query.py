"""
PitchIQ Natural Language to SQL and On-Demand Analytics Query Engine
Converts natural language cricket queries into parameterized DuckDB SQL queries,
executes them strictly read-only, and formats results for tables and charts.
"""

import os
import re
import duckdb
from typing import Dict, Any, List, Tuple

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")

class PitchIQQueryEngine:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or DUCKDB_PATH

    def get_connection(self):
        """Always opens DuckDB in strict read-only mode to prevent any database mutations."""
        return duckdb.connect(self.db_path, read_only=True)

    def execute_safe_sql(self, sql_query: str, params: List[Any] = None) -> Dict[str, Any]:
        """
        Executes parameterized SQL query in strict read-only mode.
        """
        clean_query = sql_query.strip().rstrip(";")
        upper = clean_query.upper()

        # Reject multi-statement queries to prevent injection chaining
        if ";" in clean_query:
            return {
                "success": False,
                "error": "Multi-statement queries separated by semicolons are not permitted.",
                "sql": sql_query
            }

        # Validate read-only query starts with SELECT or WITH
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            return {
                "success": False,
                "error": "Only read-only SELECT queries are permitted.",
                "sql": sql_query
            }

        # Defense-in-depth: block DDL/DML/filesystem keywords anywhere outside string literals
        forbidden = re.search(
            r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL)\b",
            upper,
        )
        if forbidden:
            return {
                "success": False,
                "error": f"Forbidden SQL keyword '{forbidden.group(1)}' in read-only query.",
                "sql": sql_query
            }

        try:
            con = self.get_connection()
            if params:
                df = con.execute(clean_query, params).df()
            else:
                df = con.execute(clean_query).df()
            con.close()

            # Cap result size to 200 rows for responsive client rendering
            df_display = df.head(200)
            columns = df_display.columns.tolist()
            rows = df_display.fillna("").to_dict(orient="records")

            return {
                "success": True,
                "sql": clean_query,
                "params": params or [],
                "row_count": len(df),
                "columns": columns,
                "data": rows
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "sql": clean_query,
                "params": params or []
            }

    def natural_language_to_sql(self, user_question: str) -> Tuple[str, List[Any]]:
        """
        Compiles natural language cricket queries into parameterized SQL templates
        with separate parameter values for safe execution.
        """
        q = user_question.lower().strip()

        # 1. Top run scorers
        if any(k in q for k in ["top run scorer", "most runs", "leading run", "highest runs", "orange cap"]):
            limit = 10
            m = re.search(r'top\s+(\d+)', q)
            if m:
                limit = min(50, max(1, int(m.group(1))))
            sql = "SELECT batter, matches, balls_faced, total_runs, strike_rate, average, fours, sixes FROM player_batting_summary ORDER BY total_runs DESC LIMIT ?"
            return sql, [limit]

        # 2. Top wicket takers
        if any(k in q for k in ["top wicket", "most wickets", "leading wicket", "purple cap"]):
            limit = 10
            m = re.search(r'top\s+(\d+)', q)
            if m:
                limit = min(50, max(1, int(m.group(1))))
            sql = "SELECT bowler, bowler_type, matches, overs, wickets, economy, bowling_average FROM player_bowling_summary ORDER BY wickets DESC LIMIT ?"
            return sql, [limit]

        # 3. Specific player vs bowling type (e.g. Kohli vs Left-arm Pace)
        match_vs = re.search(r'([a-zA-Z\s]+)\s+(?:against|vs|v)\s+([a-zA-Z\s\-]+)', q)
        if match_vs and any(k in q for k in ["bowling", "pace", "spin"]):
            p_name = "%" + match_vs.group(1).replace("stats", "").replace("how does", "").strip().split()[-1] + "%"
            b_type = "%" + match_vs.group(2).strip() + "%"
            sql = """SELECT 
    batter, bowler_type,
    COUNT(*) as balls_faced,
    SUM(batter_runs) as runs,
    SUM(is_wicket) as dismissals,
    ROUND(SUM(batter_runs) * 100.0 / NULLIF(COUNT(*), 0), 2) as strike_rate,
    ROUND(SUM(batter_runs) * 1.0 / NULLIF(SUM(is_wicket), 0), 2) as average
FROM deliveries 
WHERE LOWER(batter) LIKE ? AND LOWER(bowler_type) LIKE ?
GROUP BY batter, bowler_type"""
            return sql, [p_name.lower(), b_type.lower()]

        # 4. Player lookup (e.g. "Rohit Sharma stats", "Virat Kohli")
        known_players = [
            "kohli", "sharma", "dhawan", "warner", "rahul", "dhoni", "bumrah",
            "chahal", "narine", "russell", "pant", "hardik", "surya", "suryakumar", "samson"
        ]
        for kp in known_players:
            if kp in q:
                pattern = f"%{kp}%"
                if any(k in q for k in ["bowl", "wicket", "economy"]) and kp in ["bumrah", "chahal", "narine", "kumar", "shami", "rashid"]:
                    sql = "SELECT bowler, bowler_type, matches, overs, wickets, economy, strike_rate FROM player_bowling_summary WHERE LOWER(bowler) LIKE ?"
                    return sql, [pattern]
                else:
                    sql = "SELECT batter, matches, balls_faced, total_runs, strike_rate, average, fours, sixes FROM player_batting_summary WHERE LOWER(batter) LIKE ?"
                    return sql, [pattern]

        # 5. Venue statistics
        known_venues = ["wankhede", "eden", "chinnaswamy", "chepauk", "narendra modi", "uppal", "arun jaitley"]
        for v in known_venues:
            if v in q:
                sql = """SELECT 
    venue,
    COUNT(DISTINCT match_id) as total_matches,
    ROUND(AVG(target_score - 1), 1) as avg_first_innings_score,
    MAX(target_score - 1) as highest_score
FROM matches
WHERE LOWER(venue) LIKE ?
GROUP BY venue"""
                return sql, [f"%{v}%"]

        # 6. Death overs or Powerplay phase statistics
        if any(k in q for k in ["death", "powerplay", "middle"]):
            phase = "death" if "death" in q else ("powerplay" if "powerplay" in q else "middle")
            sql = """SELECT 
    batter,
    COUNT(*) as balls_in_phase,
    SUM(batter_runs) as runs_in_phase,
    SUM(is_wicket) as dismissals,
    ROUND(SUM(batter_runs) * 100.0 / NULLIF(COUNT(*), 0), 2) as strike_rate
FROM deliveries
WHERE phase = ?
GROUP BY batter
HAVING COUNT(*) >= 150
ORDER BY strike_rate DESC
LIMIT 10"""
            return sql, [phase]

        # Default fallback
        sql = "SELECT match_id, season, date, venue, team1, team2, toss_winner, winner, target_score FROM matches ORDER BY season DESC, date DESC LIMIT ?"
        return sql, [10]

# Global query engine instance
query_engine = PitchIQQueryEngine()
