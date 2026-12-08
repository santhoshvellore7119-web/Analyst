"""
Unit tests for Stage 6: Multi-Format Prediction Engine, Top-Scorer Models & Model Cards
"""

import os
import json
import tempfile
import unittest
import numpy as np
from fastapi.testclient import TestClient

from pitchiq.engine.simulator import PitchIQSimulator, simulator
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

    def test_04_per_format_model_loading_and_distinct_probabilities(self):
        """Identical match states produce distinct probabilities for T20, ODI, and TEST; ui_enabled requires loaded model."""
        for fmt in ("T20", "ODI", "TEST"):
            self.assertIn(fmt, simulator.format_bundles, f"{fmt} booster should be loaded in simulator")
            self.assertTrue(simulator.is_format_enabled(fmt))

        base_state = {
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
            "batter": "V Kohli",
            "bowler": "JJ Bumrah",
            "batter_hand": "RHB",
            "bowler_type": "Right-arm Pace",
            "venue": "Wankhede Stadium",
        }
        p_t20 = simulator.get_ball_outcome_probs({**base_state, "format": "T20"})
        p_odi = simulator.get_ball_outcome_probs({**base_state, "format": "ODI"})
        p_test = simulator.get_ball_outcome_probs({**base_state, "format": "TEST"})

        for p in (p_t20, p_odi, p_test):
            self.assertEqual(len(p), 9)
            self.assertAlmostEqual(float(np.sum(p)), 1.0, places=3)

        self.assertFalse(np.allclose(p_t20, p_odi, atol=1e-4), "T20 and ODI models must give distinct probabilities")
        self.assertFalse(np.allclose(p_t20, p_test, atol=1e-4), "T20 and TEST models must give distinct probabilities")
        self.assertFalse(np.allclose(p_odi, p_test, atol=1e-4), "ODI and TEST models must give distinct probabilities")

        # API honors format routing cleanly
        r_odi = self.client.post("/api/predict/ball", json={**base_state, "format": "ODI"})
        r_test = self.client.post("/api/predict/ball", json={**base_state, "format": "TEST"})
        self.assertEqual(r_odi.status_code, 200)
        self.assertEqual(r_test.status_code, 200)
        self.assertEqual(r_odi.json()["model_artifact"], "ball_outcome_model_odi.txt")
        self.assertEqual(r_test.json()["model_artifact"], "ball_outcome_model_test.txt")

        # Missing artifact disables ui_enabled honestly even if JSON claimed true
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"formats": {"ODI": {"ui_enabled": True, "artifact": "nonexistent_odi.txt", "status": "GATES_PASSED"}}}, tf)
            tmp_reg = tf.name
        try:
            sim_probe = PitchIQSimulator.__new__(PitchIQSimulator)
            PitchIQSimulator.__init__(sim_probe)
            import pitchiq.engine.simulator as sim_mod
            orig_reg = sim_mod.FORMAT_REGISTRY_JSON
            sim_mod.FORMAT_REGISTRY_JSON = tmp_reg
            try:
                sim_probe.load_model()
                self.assertFalse(sim_probe.is_format_enabled("ODI"))
                self.assertFalse(sim_probe.format_registry["ODI"]["ui_enabled"])
            finally:
                sim_mod.FORMAT_REGISTRY_JSON = orig_reg
        finally:
            os.remove(tmp_reg)

    def test_05_predict_ball_request_extra_forbid_and_derivations(self):
        """PredictBallRequest rejects unknown fields with 422 and derives balls_remaining & crr when omitted."""
        bad = self.client.post("/api/predict/ball", json={"over": 4, "ball": 3, "typo_field": 99})
        self.assertEqual(bad.status_code, 422)

        t20_res = self.client.post(
            "/api/predict/ball",
            json={"format": "T20", "innings": 1, "over": 4, "ball": 3, "current_score": 38, "wickets": 1},
        )
        self.assertEqual(t20_res.status_code, 200)
        derived = t20_res.json()["derived_state"]
        self.assertEqual(derived["balls_remaining"], 93)
        self.assertAlmostEqual(derived["crr"], 8.44, places=2)

        odi_res = self.client.post(
            "/api/predict/ball",
            json={"format": "ODI", "innings": 1, "over": 4, "ball": 3, "current_score": 38, "wickets": 1},
        )
        self.assertEqual(odi_res.status_code, 200)
        self.assertEqual(odi_res.json()["derived_state"]["balls_remaining"], 273)

        zero_res = self.client.post(
            "/api/predict/ball",
            json={"format": "T20", "innings": 1, "over": 0, "ball": 1, "current_score": 0},
        )
        self.assertEqual(zero_res.status_code, 200)
        self.assertEqual(zero_res.json()["derived_state"]["balls_remaining"], 119)
        self.assertEqual(zero_res.json()["derived_state"]["crr"], 0.0)

    def test_06_predict_ball_request_range_and_consistency_validation(self):
        """PredictBallRequest enforces format, over, ball, wickets, score, innings, and cross-field consistency."""
        # 1. Invalid format -> 422
        r_fmt = self.client.post("/api/predict/ball", json={"format": "T10", "over": 2, "ball": 1})
        self.assertEqual(r_fmt.status_code, 422)
        self.assertIn("Unsupported format", r_fmt.text)

        # 2. Over limits: T20/IPL max 19, ODI max 49, TEST unbounded (e.g., over=110 allowed)
        r_t20_over = self.client.post("/api/predict/ball", json={"format": "T20", "over": 20, "ball": 1})
        self.assertEqual(r_t20_over.status_code, 422)
        self.assertIn("0-19", r_t20_over.text)

        r_ipl_over = self.client.post("/api/predict/ball", json={"format": "IPL", "over": 25, "ball": 1})
        self.assertEqual(r_ipl_over.status_code, 422)

        r_odi_over = self.client.post("/api/predict/ball", json={"format": "ODI", "over": 50, "ball": 1})
        self.assertEqual(r_odi_over.status_code, 422)
        self.assertIn("0-49", r_odi_over.text)

        r_neg_over = self.client.post("/api/predict/ball", json={"format": "TEST", "over": -1, "ball": 1})
        self.assertEqual(r_neg_over.status_code, 422)

        r_test_over = self.client.post("/api/predict/ball", json={"format": "TEST", "innings": 3, "over": 110, "ball": 4, "current_score": 320})
        self.assertEqual(r_test_over.status_code, 200)

        # 3. Ball 1-6, wickets 0-10, current_score >= 0
        for bad_payload in [
            {"ball": 0},
            {"ball": 7},
            {"wickets": -1},
            {"wickets": 11},
            {"current_score": -5},
        ]:
            resp = self.client.post("/api/predict/ball", json=bad_payload)
            self.assertEqual(resp.status_code, 422, f"Expected 422 for {bad_payload}")

        # 4. Innings limits: 1-2 for T20/IPL/ODI, 1-4 for TEST
        r_t20_inn = self.client.post("/api/predict/ball", json={"format": "T20", "innings": 3, "over": 1, "ball": 1})
        self.assertEqual(r_t20_inn.status_code, 422)
        self.assertIn("1-2", r_t20_inn.text)

        r_odi_inn = self.client.post("/api/predict/ball", json={"format": "ODI", "innings": 0, "over": 1, "ball": 1})
        self.assertEqual(r_odi_inn.status_code, 422)

        r_test_inn5 = self.client.post("/api/predict/ball", json={"format": "TEST", "innings": 5, "over": 1, "ball": 1})
        self.assertEqual(r_test_inn5.status_code, 422)
        self.assertIn("1-4", r_test_inn5.text)

        # 5. Inconsistent combinations -> 422
        r_inn1_runs = self.client.post("/api/predict/ball", json={"innings": 1, "runs_needed": 40})
        self.assertEqual(r_inn1_runs.status_code, 422)
        self.assertIn("innings 1", r_inn1_runs.text)

        r_inn1_target = self.client.post("/api/predict/ball", json={"innings": 1, "target": 180})
        self.assertEqual(r_inn1_target.status_code, 422)
        self.assertIn("target", r_inn1_target.text)

        r_inn1_rrr = self.client.post("/api/predict/ball", json={"innings": 1, "rrr": 9.5})
        self.assertEqual(r_inn1_rrr.status_code, 422)

        r_no_target = self.client.post("/api/predict/ball", json={"innings": 2, "target": 0, "runs_needed": 25})
        self.assertEqual(r_no_target.status_code, 422)

        r_mismatch = self.client.post(
            "/api/predict/ball",
            json={"innings": 2, "target": 180, "current_score": 100, "runs_needed": 50},
        )
        self.assertEqual(r_mismatch.status_code, 422)
        self.assertIn("does not match target - current_score", r_mismatch.text)

        r_too_many_balls = self.client.post(
            "/api/predict/ball",
            json={"format": "T20", "innings": 1, "balls_remaining": 150},
        )
        self.assertEqual(r_too_many_balls.status_code, 422)


if __name__ == "__main__":
    unittest.main()
