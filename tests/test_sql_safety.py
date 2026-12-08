"""
Tests for DuckDB SQL parameterization and injection safety
"""

import os
import unittest
from pitchiq.engine.nl_query import query_engine, DUCKDB_PATH
from pitchiq.data.database import has_historical_dataset

class TestSQLSafety(unittest.TestCase):
    @unittest.skipUnless(has_historical_dataset(DUCKDB_PATH), "DuckDB dataset not populated yet; run 'pitchiq build-data' first.")
    def test_parameterized_query_execution(self):
        """Verifies parameterized queries execute successfully with parameters."""
        res = query_engine.execute_safe_sql(
            "SELECT batter, total_runs FROM player_batting_summary WHERE total_runs > ? LIMIT ?",
            params=[5000, 3]
        )
        self.assertTrue(res["success"])
        self.assertLessEqual(len(res["data"]), 3)

    def test_reject_mutations(self):
        """Verifies queries with DROP, INSERT, or non-SELECT verbs are rejected."""
        res = query_engine.execute_safe_sql("DROP TABLE matches")
        self.assertFalse(res["success"])

        res2 = query_engine.execute_safe_sql("INSERT INTO matches VALUES ('1', 2024)")
        self.assertFalse(res2["success"])

    def test_reject_semicolon_chaining(self):
        """Verifies multi-statement injection attempts are rejected."""
        res = query_engine.execute_safe_sql("SELECT * FROM matches; DROP TABLE matches;")
        self.assertFalse(res["success"])
        self.assertIn("semicolon", res["error"].lower())

    def test_natural_language_compiler_produces_params(self):
        """Verifies natural language query compiler returns parameterized templates and values."""
        sql, params = query_engine.natural_language_to_sql("Kohli against pace")
        self.assertIn("?", sql)
        self.assertGreater(len(params), 0)

if __name__ == "__main__":
    unittest.main()
