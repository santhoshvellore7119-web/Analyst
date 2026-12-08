"""
Unit tests for Stage 5: Advanced Cricket Analytics & Empirical Bayes Matchups
"""

import os
import unittest
from fastapi.testclient import TestClient

from pitchiq.engine.research_engine import research_engine, DUCKDB_PATH
from pitchiq.data.database import has_historical_dataset
from pitchiq.api.server import app


@unittest.skipUnless(has_historical_dataset(DUCKDB_PATH), "DuckDB dataset not populated yet; run 'pitchiq build-data' first.")
class TestAdvancedAnalytics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_empirical_bayes_shrinkage_known_matchup(self):
        """Verifies Empirical Bayes shrinkage on known head-to-head records."""
        # Virat Kohli vs Jasprit Bumrah
        matchup = research_engine.get_empirical_bayes_matchup("V Kohli", "JJ Bumrah")
        self.assertTrue(matchup["found"])
        self.assertGreater(matchup["balls_faced"], 0)
        self.assertGreater(matchup["raw_strike_rate"], 0.0)
        self.assertGreater(matchup["shrunk_strike_rate"], 0.0)
        self.assertIn("formula", matchup)
        self.assertIn("confidence_tier", matchup)
        self.assertEqual(matchup["prior_weight_balls"], 30)

    def test_02_empirical_bayes_shrinkage_unknown_matchup(self):
        """Verifies unobserved head-to-head falls back to league-wide prior."""
        matchup = research_engine.get_empirical_bayes_matchup("NonExistentBatter123", "NonExistentBowler456")
        self.assertFalse(matchup["found"])
        self.assertEqual(matchup["balls_faced"], 0)
        self.assertGreater(matchup["shrunk_strike_rate"], 100.0) # League baseline
        self.assertEqual(matchup["confidence_tier"], "PRIOR_ONLY")

    def test_03_wagon_wheel_calculations(self):
        """Verifies authentic 360-degree shot angle and distance derivation."""
        # Query match 1082591 (or any available match)
        matches = research_engine.list_matches(limit=1)["matches"]
        self.assertGreater(len(matches), 0)
        match_id = str(matches[0]["match_id"])

        ww = research_engine.get_wagon_wheel_data(match_id=match_id)
        self.assertEqual(ww["match_id"], match_id)
        self.assertGreater(ww["total_scoring_shots"], 0)
        self.assertIn("quadrants", ww)
        self.assertIn("off_side_front", ww["quadrants"])
        self.assertIn("leg_side_front", ww["quadrants"])

        for shot in ww["shots"][:10]:
            self.assertGreaterEqual(shot["angle_deg"], 0.0)
            self.assertLessEqual(shot["angle_deg"], 360.0)
            self.assertGreater(shot["distance_m"], 0.0)

    def test_04_pitch_map_calculations(self):
        """Verifies pitch landing classifications (length and line)."""
        matches = research_engine.list_matches(limit=1)["matches"]
        match_id = str(matches[0]["match_id"])

        pm = research_engine.get_pitch_map_data(match_id=match_id)
        self.assertEqual(pm["match_id"], match_id)
        self.assertGreater(pm["total_deliveries"], 0)
        self.assertIn("length_breakdown", pm)
        self.assertIn("line_breakdown", pm)

        valid_lengths = {"yorker", "full", "good_length", "short"}
        for length in pm["length_breakdown"]:
            self.assertIn(length, valid_lengths)

    def test_05_analytics_api_endpoints(self):
        """Verifies FastAPI endpoints return 200 OK for analytics."""
        matches = research_engine.list_matches(limit=1)["matches"]
        match_id = str(matches[0]["match_id"])

        r_ww = self.client.get(f"/api/research/match/{match_id}/wagon-wheel")
        self.assertEqual(r_ww.status_code, 200)
        self.assertIn("total_scoring_shots", r_ww.json())

        r_pm = self.client.get(f"/api/research/match/{match_id}/pitch-map")
        self.assertEqual(r_pm.status_code, 200)
        self.assertIn("length_breakdown", r_pm.json())

        r_matchup = self.client.post("/api/matchup", json={"batter": "V Kohli", "bowler": "JJ Bumrah"})
        self.assertEqual(r_matchup.status_code, 200)
        self.assertTrue(r_matchup.json()["found"])
        self.assertIn("shrunk_strike_rate", r_matchup.json()["matchup"])


if __name__ == "__main__":
    unittest.main()
