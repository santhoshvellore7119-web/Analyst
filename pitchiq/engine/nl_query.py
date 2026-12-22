"""
PitchIQ Natural Language to SQL and On-Demand Analytics Query Engine
Converts natural language cricket queries into parameterized DuckDB SQL queries,
executes them strictly read-only, and formats results for tables and charts.
"""

import os
import re
import duckdb
from typing import Dict, Any, List, Tuple, Optional

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")

DUCKDB_SCHEMA_PROMPT = """DuckDB Read-Only Schema (IPL Historical Cricsheet Archive):
1. Table matches(match_id VARCHAR, format VARCHAR, competition VARCHAR, season BIGINT, date VARCHAR, venue VARCHAR, city VARCHAR, team1 VARCHAR, team2 VARCHAR, toss_winner VARCHAR, toss_decision VARCHAR, winner VARCHAR, player_of_match VARCHAR, target_score BIGINT)
2. Table deliveries(match_id VARCHAR, season BIGINT, date VARCHAR, venue VARCHAR, innings BIGINT, over BIGINT, ball BIGINT, phase VARCHAR ['powerplay'|'middle'|'death'], batting_team VARCHAR, bowling_team VARCHAR, batter VARCHAR, bowler VARCHAR, batter_hand VARCHAR ['RHB'|'LHB'], bowler_type VARCHAR ['Right-arm Pace'|'Left-arm Pace'|'Off-spin'|'Leg-spin'|'Left-arm Spin'], current_score BIGINT, wickets BIGINT, batter_runs BIGINT, extra_runs BIGINT, total_runs BIGINT, extra_type VARCHAR, is_wicket BIGINT, wicket_kind VARCHAR, outcome_class BIGINT [8=wide])
3. View player_batting_summary(batter, matches, balls_faced, total_runs, strike_rate, dismissals, average, fours, sixes)
4. View player_bowling_summary(bowler, bowler_type, matches, overs, wickets, economy, strike_rate, bowling_average)

Rules:
- Return ONLY a single valid DuckDB SELECT or WITH query (no explanation, no markdown, no semicolons).
- Always count legal balls as COUNT(CASE WHEN outcome_class != 8 THEN 1 END).
- Apply a sensible LIMIT <= 50."""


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
        # Strip SQL block and line comments before safety validation to prevent comment obfuscation
        stripped_comments = re.sub(r"/\*.*?\*/", " ", sql_query or "", flags=re.DOTALL)
        stripped_comments = re.sub(r"--[^\r\n]*", " ", stripped_comments)
        clean_query = stripped_comments.strip().rstrip(";")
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

        # 4. Dynamic player lookup (works for any batter or bowler, e.g. "Babar Azam stats" or "Bumrah economy")
        player_m = re.search(r'(?:stats\s+(?:for|of)\s+|profile\s+(?:for|of)\s+)([a-zA-Z][a-zA-Z\.\s\-]{1,40})$', q)
        if not player_m:
            player_m = re.search(r'^([a-zA-Z][a-zA-Z\.\s\-]{1,40}?)\s+(?:stats|batting|bowling|record|numbers|profile|economy|strike rate)$', q)
        if player_m:
            raw_name = player_m.group(1).strip()
            last_tok = raw_name.split()[-1]
            pattern = f"%{last_tok}%"
            if any(k in q for k in ["bowl", "wicket", "economy"]):
                sql = "SELECT bowler, bowler_type, matches, overs, wickets, economy, strike_rate FROM player_bowling_summary WHERE LOWER(bowler) LIKE ? ORDER BY wickets DESC"
                return sql, [pattern]
            sql = "SELECT batter, matches, balls_faced, total_runs, strike_rate, average, fours, sixes FROM player_batting_summary WHERE LOWER(batter) LIKE ? ORDER BY total_runs DESC"
            return sql, [pattern]

        # 5. Venue statistics (supports explicit city/ground OR "at <venue>")
        venue_m = re.search(r'(?:at|in|venue)\s+([a-zA-Z\s]{3,40})$', q)
        known_venues = ["wankhede", "eden", "chinnaswamy", "chepauk", "narendra modi", "uppal", "arun jaitley", "lord", "melbourne", "mcG"]
        venue_kw = next((v.lower() for v in known_venues if v.lower() in q), None)
        if not venue_kw and venue_m and any(k in q for k in ["score", "venue", "ground", "stadium", "par", "matches", "average"]):
            venue_kw = venue_m.group(1).strip()
        if venue_kw:
            sql = """SELECT 
    venue,
    COUNT(DISTINCT match_id) as total_matches,
    ROUND(AVG(NULLIF(target_score, 0) - 1), 1) as avg_first_innings_score,
    MAX(NULLIF(target_score, 0) - 1) as highest_score
FROM matches
WHERE LOWER(venue) LIKE ?
GROUP BY venue"""
            return sql, [f"%{venue_kw}%"]

        # 6. Death overs or Powerplay phase statistics (batting & bowling economy)
        if any(k in q for k in ["death", "powerplay", "middle"]):
            phase = "death" if "death" in q else ("powerplay" if "powerplay" in q else "middle")
            if any(k in q for k in ["economy", "bowler", "bowling", "wicket"]):
                sql = """SELECT 
    bowler, bowler_type,
    COUNT(CASE WHEN outcome_class != 8 THEN 1 END) as legal_balls,
    SUM(total_runs) as runs_conceded,
    SUM(is_wicket) as wickets,
    ROUND(SUM(total_runs) * 6.0 / NULLIF(COUNT(CASE WHEN outcome_class != 8 THEN 1 END), 0), 2) as economy
FROM deliveries
WHERE phase = ?
GROUP BY bowler, bowler_type
HAVING COUNT(CASE WHEN outcome_class != 8 THEN 1 END) >= 120
ORDER BY economy ASC
LIMIT 15"""
                return sql, [phase]
            sql = """SELECT 
    batter,
    COUNT(CASE WHEN outcome_class != 8 THEN 1 END) as balls_in_phase,
    SUM(batter_runs) as runs_in_phase,
    SUM(is_wicket) as dismissals,
    ROUND(SUM(batter_runs) * 100.0 / NULLIF(COUNT(CASE WHEN outcome_class != 8 THEN 1 END), 0), 2) as strike_rate
FROM deliveries
WHERE phase = ?
GROUP BY batter
HAVING COUNT(*) >= 150
ORDER BY strike_rate DESC
LIMIT 10"""
            return sql, [phase]

        # 7. Bowling style queries (e.g. "left-arm spin bowlers", "leg-spin economy")
        for tok, style_val in [
            ("left-arm spin", "Left-arm Spin"),
            ("left arm spin", "Left-arm Spin"),
            ("leg-spin", "Leg-spin"),
            ("leg spin", "Leg-spin"),
            ("off-spin", "Off-spin"),
            ("off spin", "Off-spin"),
            ("left-arm pace", "Left-arm Pace"),
            ("left arm pace", "Left-arm Pace"),
        ]:
            if tok in q:
                sql = """SELECT bowler, bowler_type, matches, overs, wickets, economy, strike_rate
FROM player_bowling_summary
WHERE bowler_type = ?
ORDER BY wickets DESC
LIMIT 15"""
                return sql, [style_val]

        # Default fallback
        sql = "SELECT match_id, season, date, venue, team1, team2, toss_winner, winner, target_score FROM matches ORDER BY season DESC, date DESC LIMIT ?"
        return sql, [10]

    @staticmethod
    def _extract_sql_from_llm(raw_text: str) -> str:
        txt = str(raw_text or "").strip()
        fence = re.search(r"```(?:sql)?\s*(.*?)```", txt, flags=re.IGNORECASE | re.DOTALL)
        if fence:
            txt = fence.group(1).strip()
        return txt.rstrip(";").strip()

    def smart_query(
        self,
        user_question: str,
        llm_config: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """Executes schema-aware LLM SQL generation when available and falls back to safe templates."""
        from pitchiq.engine.ai_provider import generate_text, get_provider_status

        tmpl_sql, tmpl_params = self.natural_language_to_sql(user_question)
        is_generic_fallback = "ORDER BY season DESC, date DESC LIMIT ?" in tmpl_sql

        status = get_provider_status(llm_config)
        if is_generic_fallback and status.get("is_llm_available"):
            prompt = f"{DUCKDB_SCHEMA_PROMPT}\n\nQuestion: {user_question}\nSQL:"
            sys_msg = "Generate strictly one safe read-only DuckDB SELECT query matching the schema."
            gen_txt, llm_meta = generate_text(prompt, system=sys_msg, config=llm_config, timeout=6.0, max_tokens=220, temperature=0.0)
            candidate_sql = self._extract_sql_from_llm(gen_txt or "")
            if candidate_sql:
                res = self.execute_safe_sql(candidate_sql)
                if res.get("success"):
                    res["generated_sql"] = candidate_sql
                    res["sql_engine"] = f"LLM_SCHEMA_AGENT ({llm_meta.get('provider')})"
                    return res
                # Single schema-correction retry if DuckDB returned an execution error
                retry_prompt = (
                    f"{DUCKDB_SCHEMA_PROMPT}\n\nQuestion: {user_question}\n"
                    f"Previous SQL failed with error: {res.get('error')}\nCorrected SQL:"
                )
                gen_txt2, _ = generate_text(retry_prompt, system=sys_msg, config=llm_config, timeout=6.0, max_tokens=220, temperature=0.0)
                candidate_sql2 = self._extract_sql_from_llm(gen_txt2 or "")
                if candidate_sql2:
                    res2 = self.execute_safe_sql(candidate_sql2)
                    if res2.get("success"):
                        res2["generated_sql"] = candidate_sql2
                        res2["sql_engine"] = f"LLM_SCHEMA_AGENT ({llm_meta.get('provider')})"
                        return res2

        res = self.execute_safe_sql(tmpl_sql, params=tmpl_params)
        res["generated_sql"] = tmpl_sql
        res["sql_engine"] = "TEMPLATE"
        return res


# Global query engine instance
query_engine = PitchIQQueryEngine()
