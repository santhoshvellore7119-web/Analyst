"""
Unit tests for Stage 6: Multi-Format Prediction Engine, Top-Scorer Models & Model Cards
"""

import unittest
from fastapi.testclient import TestClient

from pitchiq.engine.simulator import simulator
from pitchiq.api.server import app


class TestPredictionsEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_test_match_simulation_session_dynamics(self):
        """Verifies Test match simulation outputs Win/Draw/Loss probabilities."""
        state = {
            "day": 4,
            "session": 2,
            "innings": 4,
            "current_score": 180,
            "wickets": 4,
            "target": 290
        }
        res = simulator.simulate_test_match(state, n_sims=3000)
        self.assertEqual(res["format"], "TEST")
        self.assertIn("win_probability", res)
        self.assertIn("draw_probability", res)
        self.assertIn("loss_probability", res)
        total_p = round(res["win_probability"] + res["draw_probability"] + res["loss_probability"], 1)
        self.assertAlmostEqual(total_p, 1.0, delta=0.05)
        self.assertGreater(res["projected_innings_score"], 180)

    def test_02_predict_top_scorer_probabilities(self):
        """Verifies top-scorer run distribution simulations across a batting lineup."""
        lineup = [
            {"name": "Virat Kohli", "position": 3, "average": 48.5, "strike_rate": 138.0},
            {"name": "Faf du Plessis", "position": 1, "average": 36.2, "strike_rate": 132.5},
            {"name": "Glenn Maxwell", "position": 4, "average": 26.0, "strike_rate": 154.0},
            {"name": "Dinesh Karthik", "position": 6, "average": 22.0, "strike_rate": 160.0}
        ]
        results = simulator.predict_top_scorer(lineup, format="T20", n_sims=4000)
        self.assertEqual(len(results), 4)

        # Probabilities of top scorer across lineup should sum to approx 100%
        sum_p_top = sum(r["p_top_scorer_pct"] for r in results)
        self.assertAlmostEqual(sum_p_top, 100.0, delta=2.5)

        for r in results:
            self.assertGreaterEqual(r["p_50_plus_pct"], 0.0)
            self.assertLessEqual(r["p_50_plus_pct"], 100.0)
            self.assertGreater(r["expected_mean_runs"], 0.0)

    def test_03_prediction_api_endpoints(self):
        """Verifies /api/predict/top-scorer, /api/predict/test-match, and /api/models/card endpoints."""
        # 1. Top scorer endpoint
        r_top = self.client.post("/api/predict/top-scorer", json={
            "batters": [
                {"name": "Rohit Sharma", "position": 1, "average": 32.0, "strike_rate": 135.0},
                {"name": "Suryakumar Yadav", "position": 3, "average": 44.0, "strike_rate": 168.0}
            ],
            "format": "T20",
            "n_sims": 2000
        })
        self.assertEqual(r_top.status_code, 200)
        self.assertEqual(len(r_top.json()["predictions"]), 2)

        # 2. Test match endpoint
        r_test = self.client.post("/api/predict/test-match", json={
            "day": 3,
            "session": 1,
            "innings": 2,
            "current_score": 140,
            "wickets": 3
        })
        self.assertEqual(r_test.status_code, 200)
        self.assertIn("win_probability", r_test.json())

        # 3. Model card endpoint
        r_card = self.client.get("/api/models/card")
        self.assertEqual(r_card.status_code, 200)
        self.assertEqual(r_card.json()["model_card_version"], "2.0.0")
        self.assertIn("metrics", r_card.json())


if __name__ == "__main__":
    unittest.main()
