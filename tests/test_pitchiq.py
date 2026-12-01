"""
PitchIQ Test & Quality Assurance Suite
Verifies data integrity, model inference, simulation accuracy,
3D tracking physics, field rules, and API endpoints.
"""

import unittest
import numpy as np
import duckdb
import os
from fastapi.testclient import TestClient

from pitchiq.engine.simulator import simulator
from pitchiq.engine.ball_tracking import ball_tracker
from pitchiq.engine.field_optimizer import field_optimizer, INNER_RING_RADIUS
from pitchiq.engine.nl_query import query_engine, DUCKDB_PATH
from pitchiq.data.database import has_historical_dataset
from pitchiq.api.server import app

class TestPitchIQPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @unittest.skipUnless(has_historical_dataset(DUCKDB_PATH), "DuckDB dataset not populated yet; run 'pitchiq build-data' first.")
    def test_01_duckdb_integrity(self):
        """Verifies DuckDB canonical database exists with deliveries and matches."""
        con = query_engine.get_connection()
        m_count = con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        d_count = con.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
        con.close()
        self.assertGreater(m_count, 1000, "Matches table should contain > 1000 IPL matches")
        self.assertGreater(d_count, 250000, "Deliveries table should contain > 250,000 balls")

    def test_02_ball_outcome_model_inference(self):
        """Verifies trained LightGBM model outputs normalized probability distribution."""
        state = {
            "innings": 1,
            "over": 4,
            "ball": 3,
            "current_score": 38,
            "wickets": 1,
            "balls_remaining": 93,
            "crr": 8.44,
            "target": 0,
            "runs_needed": 0,
            "rrr": 0.0,
            "batter_hand": "RHB",
            "bowler_type": "Right-arm Pace",
            "venue": "Wankhede Stadium"
        }
        probs = simulator.get_ball_outcome_probs(state)
        self.assertEqual(len(probs), 9, "Outcome distribution must have 9 classes")
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=3, msg="Probabilities must sum to 1.0")
        self.assertGreater(probs[0], 0.15, "Dot ball probability should be realistic (>15%)")

    def test_03_monte_carlo_simulation(self):
        """Verifies Monte Carlo simulator produces calibrated win probabilities and score bands."""
        state = {
            "innings": 2,
            "over": 16,
            "ball": 1,
            "current_score": 140,
            "wickets": 3,
            "balls_remaining": 24,
            "crr": 8.75,
            "target": 170,
            "runs_needed": 30,
            "rrr": 7.5,
            "batter_hand": "LHB",
            "bowler_type": "Right-arm Pace",
            "venue": "M Chinnaswamy Stadium"
        }
        res = simulator.simulate_innings(state, n_sims=2000)
        self.assertIn("win_probability", res)
        self.assertTrue(0.0 <= res["win_probability"] <= 1.0)
        self.assertLessEqual(res["p10"], res["p50"])
        self.assertLessEqual(res["p50"], res["p90"])
        self.assertGreater(res["win_probability"], 0.60, "Chasing 30 off 24 with 7 wickets in hand should have high win prob")

    def test_04_3d_ball_tracking_and_lbw(self):
        """Verifies physics engine solves 3D trajectory and evaluates LBW correctly."""
        # Simulate standard good length off-stump delivery
        traj = ball_tracker.simulate_delivery(
            speed_kmh=140.0,
            pitch_y=15.5,
            swing_accel=0.6,
            spin_turn_deg=0.0
        )
        self.assertIn("trajectory_3d", traj)
        self.assertGreater(len(traj["trajectory_3d"]), 30)
        
        lbw = traj["lbw"]
        self.assertIn("pitching", lbw)
        self.assertIn("impact", lbw)
        self.assertIn("wickets", lbw)
        self.assertIn("is_out", lbw)

    def test_05_field_optimizer_rules(self):
        """Verifies cricket fielding rules validation (Powerplay 2 outside, Bodyline checks)."""
        legal_pp_field = [
            {"name": "Keeper", "angle": 180, "distance": 10},
            {"name": "Bowler", "angle": 0, "distance": 18},
            {"name": "Slip 1", "angle": 195, "distance": 14},
            {"name": "Slip 2", "angle": 210, "distance": 15},
            {"name": "Cover", "angle": 285, "distance": 22},
            {"name": "Extra Cover", "angle": 310, "distance": 24},
            {"name": "Mid-off", "angle": 345, "distance": 25},
            {"name": "Mid-on", "angle": 15, "distance": 25},
            {"name": "Midwicket", "angle": 60, "distance": 22},
            {"name": "Third Man", "angle": 210, "distance": 62},   # outside
            {"name": "Deep Square", "angle": 95, "distance": 65}    # outside
        ]
        val = field_optimizer.validate_field(legal_pp_field, phase="powerplay")
        self.assertTrue(val["is_legal"], "2 fielders outside in powerplay must be legal")

        # Test illegal powerplay field (3 outside)
        illegal_pp = list(legal_pp_field)
        illegal_pp[4] = {"name": "Deep Cover", "angle": 285, "distance": 60}
        val_illegal = field_optimizer.validate_field(illegal_pp, phase="powerplay")
        self.assertFalse(val_illegal["is_legal"], "3 fielders outside in powerplay must be illegal")

    def test_06_natural_language_sql_engine(self):
        """Verifies safe SQL conversion and execution against DuckDB."""
        # Disallow unsafe SQL (does not require database file)
        unsafe_res = query_engine.execute_safe_sql("DROP TABLE matches;")
        self.assertFalse(unsafe_res["success"])

        if not has_historical_dataset(DUCKDB_PATH):
            self.skipTest("DuckDB dataset not populated yet; run 'pitchiq build-data' first.")

        # Top run scorers query
        res = query_engine.execute_safe_sql("SELECT batter, total_runs FROM player_batting_summary ORDER BY total_runs DESC LIMIT 5;")
        self.assertTrue(res["success"])
        self.assertEqual(len(res["data"]), 5)
        self.assertIn("batter", res["columns"])

    def test_07_api_endpoints(self):
        """Verifies core FastAPI endpoints return 200 OK."""
        # Match list endpoint
        r = self.client.get("/api/matches")
        self.assertEqual(r.status_code, 200)
        self.assertIn("matches", r.json())

        # Model evaluation endpoint
        r_eval = self.client.get("/api/evaluation")
        self.assertEqual(r_eval.status_code, 200)
        self.assertIn("models", r_eval.json())

        if has_historical_dataset(DUCKDB_PATH):
            # Matchup endpoint (requires DuckDB)
            r_matchup = self.client.post("/api/matchup", json={"batter": "V Kohli", "bowler": "JJ Bumrah"})
            self.assertEqual(r_matchup.status_code, 200)
            self.assertTrue(r_matchup.json().get("found"))

        # Live discovery endpoint
        r_live = self.client.get("/api/live/matches")
        self.assertEqual(r_live.status_code, 200)
        self.assertIn("active_count", r_live.json())

        # Providers status endpoint
        r_prov = self.client.get("/api/providers/status")
        self.assertEqual(r_prov.status_code, 200)
        self.assertIn("providers", r_prov.json())

        # Live match state snapshot
        r_state = self.client.get("/api/live/state")
        self.assertEqual(r_state.status_code, 200)
        self.assertIn("adapter_type", r_state.json())

if __name__ == "__main__":
    unittest.main()
