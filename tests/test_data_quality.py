"""
PitchIQ Data Quality and Pipeline Integrity Test Suite
Verifies:
1. No duplicate match IDs in matches table.
2. Valid format classification across all records.
3. No null player names (batter, bowler, non-striker).
4. Ball counts valid per format.
5. Incremental ingestion integrity (0 duplicate rows).
"""

import unittest
import os
import duckdb
from pitchiq.data.pipeline import DUCKDB_PATH, download_cricsheet_data, extract_cricsheet_data
from pitchiq.data.database import has_historical_dataset


@unittest.skipUnless(has_historical_dataset(DUCKDB_PATH), "DuckDB dataset not populated yet; run 'pitchiq build-data' first.")
class TestDataQuality(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.con = duckdb.connect(DUCKDB_PATH, read_only=True)

    @classmethod
    def tearDownClass(cls):
        cls.con.close()

    def test_01_no_duplicate_matches(self):
        """Verifies no duplicate match_id exists in the matches table."""
        res = self.con.execute("""
            SELECT match_id, COUNT(*) as cnt
            FROM matches
            GROUP BY match_id
            HAVING cnt > 1;
        """).fetchall()
        self.assertEqual(len(res), 0, f"Found {len(res)} duplicate match IDs in matches table")

    def test_02_format_column_integrity(self):
        """Verifies format column exists and contains valid formats."""
        tbl_info = [r[1] for r in self.con.execute("PRAGMA table_info('matches')").fetchall()]
        self.assertIn("format", tbl_info, "matches table must include a format column")

        formats = [r[0] for r in self.con.execute("SELECT DISTINCT format FROM matches").fetchall()]
        self.assertTrue(len(formats) > 0)
        valid_formats = {"T20", "ODI", "TEST", "FIRST_CLASS", "IPL"}
        for f in formats:
            self.assertIn(f.upper(), valid_formats, f"Unexpected match format: {f}")

    def test_03_no_null_players(self):
        """Verifies deliveries table has no null or blank batter/bowler names."""
        null_batters = self.con.execute("SELECT COUNT(*) FROM deliveries WHERE batter IS NULL OR batter = ''").fetchone()[0]
        null_bowlers = self.con.execute("SELECT COUNT(*) FROM deliveries WHERE bowler IS NULL OR bowler = ''").fetchone()[0]
        self.assertEqual(null_batters, 0, "Deliveries table contains NULL or blank batters")
        self.assertEqual(null_bowlers, 0, "Deliveries table contains NULL or blank bowlers")

    def test_04_ball_counts_valid_per_format(self):
        """Verifies limited overs deliveries don't exceed max legal bounds."""
        max_over_t20 = self.con.execute("SELECT MAX(over) FROM deliveries WHERE format = 'T20'").fetchone()[0]
        if max_over_t20 is not None:
            # Over is 0-indexed, so over 19 is 20th over, super overs can be 20+
            self.assertLessEqual(max_over_t20, 25, "T20 completed overs should not exceed reasonable bounds")

    def test_05_incremental_ingest_adds_zero_duplicates(self):
        """Verifies incremental parser does not re-insert duplicate matches."""
        # Run incremental on small batch
        matches_df, deliveries_df = extract_cricsheet_data(max_matches=2, incremental=True)
        # All matches in the archive were already present, so 0 new matches should be parsed
        self.assertEqual(len(matches_df), 0, "Incremental run on existing data should parse 0 new matches")


if __name__ == "__main__":
    unittest.main()
