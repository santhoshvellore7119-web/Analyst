"""
PitchIQ Release-Gate, Calibration, Coupled Simulation, DLS, & /v1 API Contract Suite
"""

import os
import json
import time
import unittest
from fastapi.testclient import TestClient

from pitchiq.engine.simulator import simulator
from pitchiq.api.server import app

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_REPORT_PATH = os.path.join(REPO_ROOT, "reports", "evaluation_report.json")


class TestModelReleaseGatesAndV1Api(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_release_gates_baseline_ece_and_bootstrap(self):
        """Enforces Section 10 quantitative gates: beats baseline, ECE < 2%, bootstrap CI excludes 0."""
        self.assertTrue(os.path.exists(EVAL_REPORT_PATH), "evaluation_report.json must exist")
        with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
            rep = json.load(f)

        bm = rep["models"]["ball_outcome_multiclass"]
        self.assertLess(bm["test_log_loss"], bm["baseline_log_loss"])
        self.assertTrue(bm["bootstrap_vs_baseline"]["excludes_zero"])
        self.assertTrue(bm["ablation_study"]["bootstrap_vs_state_only"]["excludes_zero"])
        self.assertLess(bm["calibration"]["ece_mean_pct"], 2.0)
        self.assertIn("gates", rep)
        self.assertTrue(rep["gates"]["overall_ece_under_2_pct"])
        self.assertTrue(rep["gates"]["every_slice_ece_under_4_pct"])
        self.assertTrue(rep["gates"]["all_passed"])
        self.assertIn("data_version", rep)
        self.assertIn("git_commit", rep)
        self.assertIn("row_counts", rep)

    def test_02_monotonic_win_probability_sanity_properties(self):
        """Enforces monotonic sanity: boundary states (1.0/0.0) and directional score/wicket shifts."""
        won = simulator.simulate_innings(
            {"innings": 2, "current_score": 180, "target": 180, "wickets": 3, "balls_remaining": 10},
            n_sims=1000, seed=42,
        )
        self.assertEqual(won["win_probability"], 1.0)

        lost = simulator.simulate_innings(
            {"innings": 2, "current_score": 140, "target": 180, "wickets": 10, "balls_remaining": 12},
            n_sims=1000, seed=42,
        )
        self.assertEqual(lost["win_probability"], 0.0)

        low_score = simulator.simulate_innings(
            {"innings": 2, "over": 14, "current_score": 110, "target": 175, "wickets": 3, "balls_remaining": 36},
            n_sims=3000, seed=99,
        )
        high_score = simulator.simulate_innings(
            {"innings": 2, "over": 14, "current_score": 150, "target": 175, "wickets": 3, "balls_remaining": 36},
            n_sims=3000, seed=99,
        )
        self.assertGreater(high_score["win_probability"], low_score["win_probability"])

        few_wkts = simulator.simulate_innings(
            {"innings": 2, "over": 12, "current_score": 100, "target": 175, "wickets": 1, "balls_remaining": 48},
            n_sims=3000, seed=99,
        )
        many_wkts = simulator.simulate_innings(
            {"innings": 2, "over": 12, "current_score": 100, "target": 175, "wickets": 7, "balls_remaining": 48},
            n_sims=3000, seed=99,
        )
        self.assertLessEqual(many_wkts["win_probability"], few_wkts["win_probability"])

        # Incomplete lineup must report lineup_known=False and widen interval instead of inventing Batter 3..11
        full_xi = ["V Kohli", "F du Plessis", "RM Patidar", "GJ Maxwell", "KD Karthik", "MK Lomror", "Swapnil Singh", "KV Sharma", "Mohammed Siraj", "Yash Dayal", "LH Ferguson"]
        r_unknown = simulator.simulate_innings(
            {"innings": 2, "over": 4, "current_score": 38, "target": 175, "wickets": 0, "balls_remaining": 96, "batter": "V Kohli", "non_striker": "F du Plessis"},
            n_sims=2000, seed=42,
        )
        r_known = simulator.simulate_innings(
            {"innings": 2, "over": 4, "current_score": 38, "target": 175, "wickets": 0, "balls_remaining": 96, "batter": "V Kohli", "non_striker": "F du Plessis"},
            n_sims=2000, seed=42, lineup=full_xi,
        )
        self.assertFalse(r_unknown["lineup_known"])
        self.assertIsNotNone(r_unknown["uncertainty_note"])
        self.assertTrue(r_known["lineup_known"])
        width_unk = r_unknown["win_prob_interval_80"][1] - r_unknown["win_prob_interval_80"][0]
        width_kn = r_known["win_prob_interval_80"][1] - r_known["win_prob_interval_80"][0]
        self.assertGreaterEqual(width_unk, width_kn)

    def test_03_deterministic_replay_and_10k_latency_sla(self):
        """Enforces D5 byte-for-byte determinism with fixed seed and <5s budget for 10,000 paths."""
        state = {"innings": 2, "over": 8, "current_score": 68, "target": 178, "wickets": 2, "balls_remaining": 72}
        t0 = time.time()
        r1 = simulator.simulate_innings(state, n_sims=10000, seed=2027)
        elapsed = time.time() - t0
        r2 = simulator.simulate_innings(state, n_sims=10000, seed=2027)

        self.assertEqual(r1, r2)
        self.assertLess(elapsed, 5.0)
        self.assertIn("win_prob_interval_80", r1)
        self.assertIn("coupled_top_scorers", r1)

    def test_04_dls_rain_reset_targets(self):
        """Verifies Feature A9 DLS-style resource scaling for full vs shortened chases."""
        full = simulator.compute_dls_target(team1_score=180, overs_team1_max=20.0, overs_team2_max=20.0, format_name="T20")
        self.assertEqual(full["par_score"], 180)
        self.assertEqual(full["revised_target"], 181)

        reduced = simulator.compute_dls_target(team1_score=180, overs_team1_max=20.0, overs_team2_max=10.0, format_name="T20")
        self.assertLess(reduced["revised_target"], 180)
        self.assertGreater(reduced["revised_target"], 90)

    def test_05_v1_api_contracts_webhooks_and_audit_logs(self):
        """Verifies production /v1/* endpoints, webhooks registration, and API audit logging."""
        r_m = self.client.get("/v1/matches")
        self.assertEqual(r_m.status_code, 200)
        self.assertEqual(r_m.json()["api_version"], "v1")

        r_sim = self.client.post("/v1/simulate", json={
            "state": {"innings": 1, "over": 5, "current_score": 44, "wickets": 1, "balls_remaining": 90},
            "n_sims": 1000,
            "seed": 7,
        })
        self.assertEqual(r_sim.status_code, 200)
        self.assertLess(r_sim.json()["elapsed_ms"], 5000.0)

        r_dls = self.client.post("/v1/dls", json={"team1_score": 280, "overs_team1_max": 50.0, "overs_team2_max": 35.0, "format": "ODI"})
        self.assertEqual(r_dls.status_code, 200)
        self.assertLess(r_dls.json()["revised_target"], 280)

        r_comm = self.client.post("/v1/commentary/parse", json={"text": "Bumrah to Kohli, FOUR, full outside off, cover drive through extra cover"})
        self.assertEqual(r_comm.status_code, 200)
        self.assertEqual(r_comm.json()["shot_zone"], "Extra Cover")

        r_wh = self.client.post("/v1/webhooks", json={"url": "https://example.com/hook", "events": ["WICKET"]})
        self.assertEqual(r_wh.status_code, 200)
        self.assertTrue(r_wh.json()["registered"])

        r_mod = self.client.get("/v1/models")
        self.assertEqual(r_mod.status_code, 200)
        self.assertIn("evaluation", r_mod.json())

        r_aud = self.client.get("/v1/audit-logs")
        self.assertEqual(r_aud.status_code, 200)
        self.assertGreaterEqual(r_aud.json()["count"], 5)


if __name__ == "__main__":
    unittest.main()
