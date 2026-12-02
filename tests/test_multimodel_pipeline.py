"""
End-to-end verification tests for PitchIQ's multi-model & multi-source live pipeline:
1. AnalystPostClassifier pure-JSON NLP predictions & holdout evaluation report
2. Calibrated LightGBM Test W/D/L model integration in simulate_test_match
3. Win-probability Beta calibrator loading & out-of-sample evaluation in PitchIQSimulator
4. MatchAccumulator ball-by-ball time-travel snapshots
5. FastAPI /api/live/all-sources, /api/live/select-match, /api/live/analyst-posts,
   /api/live/timeline, and /api/live/ball/{seq}
"""

import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.api.server import app
from pitchiq.engine.accumulator import MatchAccumulator
from pitchiq.engine.analyst_posts import analyst_classifier
from pitchiq.engine.simulator import simulator


class TestMultiModelPipeline(unittest.TestCase):
    def test_01_analyst_post_classifier_and_report(self):
        self.assertTrue(analyst_classifier.loaded)
        pitch_res = analyst_classifier.classify(
            "Flat batting road with true bounce and zero seam movement for bowlers."
        )
        bowl_res = analyst_classifier.classify(
            "Double-wicket maiden! Two sharp yorkers trigger a sudden batting collapse."
        )
        self.assertEqual(pitch_res["topic"], "PITCH_CONDITIONS")
        self.assertEqual(pitch_res["edge"], "BATTING_EDGE")
        self.assertEqual(bowl_res["topic"], "MOMENTUM_SWING")
        self.assertEqual(bowl_res["edge"], "BOWLING_EDGE")
        self.assertGreater(pitch_res["signed_edge_score"], 0)
        self.assertLess(bowl_res["signed_edge_score"], 0)

        rep_path = REPO_ROOT / "reports" / "analyst_model_report.json"
        self.assertTrue(rep_path.exists())
        with open(rep_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertTrue(rep["gates"]["all_passed"])
        self.assertGreaterEqual(rep["holdout_metrics"]["topic_accuracy_pct"], 85.0)
        self.assertGreaterEqual(rep["holdout_metrics"]["edge_accuracy_pct"], 85.0)

    def test_02_test_wdl_model_integrated_and_calibrated(self):
        self.assertIsNotNone(simulator.test_wdl_model)
        trailing = simulator.simulate_test_match(
            {
                "format": "TEST",
                "day": 4,
                "session": 3,
                "innings": 4,
                "current_score": 140,
                "wickets": 8,
                "target": 360,
                "venue": "Lord's",
            },
            n_sims=500,
        )
        leading = simulator.simulate_test_match(
            {
                "format": "TEST",
                "day": 4,
                "session": 3,
                "innings": 4,
                "current_score": 310,
                "wickets": 3,
                "target": 325,
                "venue": "Lord's",
            },
            n_sims=500,
        )
        self.assertEqual(trailing["wdl_method"], "CALIBRATED_LGBM_TEST_WDL")
        total_p = trailing["win_probability"] + trailing["draw_probability"] + trailing["loss_probability"]
        self.assertLessEqual(abs(total_p - 1.0), 0.02)
        self.assertGreater(leading["win_probability"], trailing["win_probability"])

        rep_path = REPO_ROOT / "reports" / "test_wdl_report.json"
        self.assertTrue(rep_path.exists())
        with open(rep_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertTrue(rep["gates"]["all_passed"])

    def test_03_winprob_calibrator_loaded_and_passed(self):
        self.assertTrue(bool(simulator.winprob_calibrator))
        rep_path = REPO_ROOT / "reports" / "winprob_calibration_report.json"
        self.assertTrue(rep_path.exists())
        with open(rep_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertTrue(rep["all_passed"])

    def test_04_match_accumulator_time_travel(self):
        acc = MatchAccumulator(max_frames=100)
        acc.reset({"match_id": "test_m1", "team1": "India", "team2": "Australia", "venue": "MCG"})
        f1 = acc.record_frame(
            {"delivery": {"over": 0, "ball": 1, "current_score": 4, "total_runs": 4, "wickets": 0}, "simulation": {"win_probability": 0.52}}
        )
        f2 = acc.record_frame(
            {"delivery": {"over": 0, "ball": 2, "current_score": 4, "total_runs": 0, "wickets": 1, "is_wicket": True}, "simulation": {"win_probability": 0.39}}
        )
        self.assertEqual(f1["ball_seq"], 1)
        self.assertEqual(f2["ball_seq"], 2)
        self.assertEqual(f2["event_badge"], "W")
        recalled_1 = acc.get_frame(1)
        self.assertIsNotNone(recalled_1)
        self.assertEqual(recalled_1["delivery"]["current_score"], 4)
        self.assertEqual(recalled_1["simulation"]["win_probability"], 0.52)
        self.assertEqual(len(acc.get_index_summary()), 2)

    def test_05_api_all_sources_select_posts_and_timeline(self):
        with TestClient(app) as client:
            r_src = client.get("/api/live/all-sources")
            self.assertEqual(r_src.status_code, 200)
            d_src = r_src.json()
            self.assertIn("prompt", d_src)
            self.assertTrue({"IPL", "T20", "ODI", "TEST"}.issubset(set(d_src["by_format"].keys())))
            odi_candidates = [m for m in d_src["by_format"]["ODI"] if not m["is_live"]]
            self.assertGreaterEqual(len(odi_candidates), 1)

            chosen = odi_candidates[0]
            r_sel = client.post("/api/live/select-match", json={"match_id": chosen["match_id"], "format": "ODI", "speed": 5.0})
            self.assertEqual(r_sel.status_code, 200)
            self.assertTrue(r_sel.json()["success"])
            self.assertEqual(r_sel.json()["format"], "ODI")

            r_post = client.post(
                "/api/live/analyst-posts",
                json={
                    "author": "Ricky Ponting",
                    "role": "Ex-Captain",
                    "text": "Flat pitch with quick outfield; batting second looks much easier under lights.",
                },
            )
            self.assertEqual(r_post.status_code, 200)
            self.assertEqual(r_post.json()["post"]["edge"], "BATTING_EDGE")

            r_c1 = client.post("/api/live/ingest-commentary", json={"text": "0.1 Bumrah to Kohli, FOUR! Crisp cover drive past point.", "target": 280})
            self.assertEqual(r_c1.status_code, 200)
            seq_1 = r_c1.json()["latest_packet"]["ball_seq"]
            r_c2 = client.post("/api/live/ingest-commentary", json={"text": "0.2 Bumrah to Kohli, OUT! Clean bowled by sharp yorker.", "target": 280})
            self.assertEqual(r_c2.status_code, 200)

            r_tl = client.get("/api/live/timeline")
            self.assertEqual(r_tl.status_code, 200)
            self.assertGreaterEqual(r_tl.json()["total_balls"], 2)

            r_prev = client.get(f"/api/live/ball/{seq_1}")
            self.assertEqual(r_prev.status_code, 200)
            self.assertEqual(r_prev.json()["delivery"]["runs_batter"], 4)

            r_miss = client.get("/api/live/ball/999999")
            self.assertEqual(r_miss.status_code, 404)


if __name__ == "__main__":
    unittest.main()
