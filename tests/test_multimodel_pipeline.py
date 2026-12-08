"""
End-to-end verification tests for PitchIQ's multi-model & multi-source live pipeline:
1. AnalystPostClassifier pure-JSON NLP predictions & holdout report (display-only)
2. Calibrated LightGBM Test W/D/L model integration in simulate_test_match
3. Win-probability calibrator loading in PitchIQSimulator
4. MatchAccumulator source-isolated ball-by-ball time-travel snapshots
5. Fresh-clone API discovery, analyst post classification, & timeline recall (IPL fallback when ODI not built)
6. Optional multi-format ODI selection (skips cleanly if ODI dataset not built)
7. Regression test: Replay -> Manual commentary ingestion never mixes timelines or duplicates balls
"""

import json
import sys
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.api.server import app
from pitchiq.engine.accumulator import MatchAccumulator, match_accumulator
from pitchiq.engine.analyst_posts import analyst_classifier
from pitchiq.engine.live_feed import live_feed
from pitchiq.engine.simulator import simulator


def _reset_live_singletons():
    import asyncio
    live_feed.stop()
    try:
        asyncio.run(live_feed.switch_adapter("MANUAL", match_id="TEST_RESET"))
    except Exception:
        pass
    live_feed.stop()
    live_feed.win_prob_history = [50.0]
    live_feed.last_win_prob = 0.5
    live_feed.event_counter = 0
    match_accumulator.reset(clear_all=True)


class TestMultiModelPipeline(unittest.TestCase):
    def setUp(self):
        _reset_live_singletons()

    def tearDown(self):
        _reset_live_singletons()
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
        self.assertTrue(rep["gates"]["in_style_passed"])
        self.assertEqual(
            rep["gates"]["all_passed"],
            bool(rep["gates"]["in_style_passed"] and rep["gates"]["external_style_passed"]),
        )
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

    def test_04_match_accumulator_time_travel_and_mode_isolation(self):
        acc = MatchAccumulator(max_frames=100)
        acc.reset({"match_id": "m_rep", "adapter_type": "REPLAY", "team1": "Team A", "team2": "Team B"})
        r1 = acc.record_frame({"adapter_type": "REPLAY", "delivery": {"over": 0, "ball": 1, "current_score": 1, "total_runs": 1, "wickets": 0}, "simulation": {"win_probability": 0.49}})
        acc.reset({"match_id": "m_man", "adapter_type": "MANUAL", "team1": "Team A", "team2": "Team B"})
        f1 = acc.record_frame({"adapter_type": "MANUAL", "delivery": {"over": 0, "ball": 1, "current_score": 4, "total_runs": 4, "wickets": 0}, "simulation": {"win_probability": 0.52}})
        f2 = acc.record_frame({"adapter_type": "MANUAL", "delivery": {"over": 0, "ball": 2, "current_score": 4, "total_runs": 0, "wickets": 1, "is_wicket": True}, "simulation": {"win_probability": 0.39}})
        self.assertEqual(r1["ball_seq"], 1)
        self.assertEqual(f1["ball_seq"], 1)
        self.assertEqual(f2["ball_seq"], 2)
        self.assertEqual(f2["event_badge"], "W")
        recalled_1 = acc.get_frame(1, mode="MANUAL")
        self.assertIsNotNone(recalled_1)
        self.assertEqual(recalled_1["delivery"]["current_score"], 4)
        self.assertEqual(len(acc.get_index_summary(mode="MANUAL")), 2)
        self.assertEqual(len(acc.get_index_summary(mode="REPLAY")), 1)

    def test_05_api_all_sources_posts_and_timeline_fresh_clone_safe(self):
        with TestClient(app) as client:
            r_src = client.get("/api/live/all-sources")
            self.assertEqual(r_src.status_code, 200)
            d_src = r_src.json()
            self.assertIn("prompt", d_src)
            self.assertIn("rss_score_only_count", d_src)
            self.assertTrue({"IPL", "T20", "ODI", "TEST"}.issubset(set(d_src["by_format"].keys())))

            # Use IPL replay if available; skip replay check only if zero simulated matches exist
            ipl_candidates = [m for m in d_src["by_format"]["IPL"] if not m["is_live"]]
            if ipl_candidates:
                chosen = ipl_candidates[0]
                r_sel = client.post("/api/live/select-match", json={"match_id": chosen["match_id"], "format": "IPL", "speed": 2.0})
                self.assertEqual(r_sel.status_code, 200)
                self.assertTrue(r_sel.json()["success"])

            r_post = client.post(
                "/api/live/analyst-posts",
                json={
                    "author": "A. Mehta (Match Analyst)",
                    "role": "Desk Analyst",
                    "text": "Flat pitch with quick outfield; batting second looks much easier under lights.",
                },
            )
            self.assertEqual(r_post.status_code, 200)
            self.assertEqual(r_post.json()["post"]["edge"], "BATTING_EDGE")

            r_c1 = client.post("/api/live/ingest-commentary", json={"text": "0.1 Bumrah to Kohli, FOUR! Crisp cover drive past point.", "target": 180})
            self.assertEqual(r_c1.status_code, 200)
            r_c2 = client.post("/api/live/ingest-commentary", json={"text": "0.2 Bumrah to Kohli, OUT! Clean bowled by sharp yorker.", "target": 180})
            self.assertEqual(r_c2.status_code, 200)

            r_tl = client.get("/api/live/timeline")
            self.assertEqual(r_tl.status_code, 200)
            tl = r_tl.json()
            self.assertEqual(tl["timeline_mode"], "MANUAL")
            self.assertEqual(tl["total_balls"], 2)

            r_prev = client.get("/api/live/ball/1")
            self.assertEqual(r_prev.status_code, 200)
            self.assertEqual(r_prev.json()["delivery"]["runs_batter"], 4)

            r_miss = client.get("/api/live/ball/999999")
            self.assertEqual(r_miss.status_code, 404)

    def test_06_api_multiformat_odi_when_dataset_built(self):
        with TestClient(app) as client:
            r_src = client.get("/api/live/all-sources")
            self.assertEqual(r_src.status_code, 200)
            odi_candidates = [m for m in r_src.json()["by_format"].get("ODI", []) if not m["is_live"]]
            if not odi_candidates:
                self.skipTest("ODI processed dataset (matches_odi.parquet) not built on this clone.")
            r_sel = client.post("/api/live/select-match", json={"match_id": odi_candidates[0]["match_id"], "format": "ODI", "speed": 2.0})
            self.assertEqual(r_sel.status_code, 200)
            self.assertEqual(r_sel.json()["format"], "ODI")

    def test_07_source_isolation_replay_never_pollutes_commentary(self):
        import asyncio
        from pitchiq.engine.adapters import ReplayAdapter

        with TestClient(app) as client:
            r_src = client.get("/api/live/all-sources")
            ipl_candidates = [m for m in r_src.json()["by_format"].get("IPL", []) if not m["is_live"]]
            if ipl_candidates:
                r_sel = client.post("/api/live/select-match", json={"match_id": ipl_candidates[0]["match_id"], "format": "IPL", "speed": 25.0})
                self.assertEqual(r_sel.status_code, 200)
                time.sleep(0.3)
            else:
                # Fresh clone without parquet/DuckDB: seed an in-memory REPLAY session and start streaming
                ad = ReplayAdapter(match_id="MEM_REPLAY", speed_multiplier=25.0, base_delay=0.1)
                ad.deliveries = [
                    {"match_id": "MEM_REPLAY", "innings": 1, "over": 0, "ball": i + 1, "batter": "Batter A", "bowler": "Bowler B", "batter_runs": 1, "total_runs": 1, "current_score": i + 1, "wickets": 0, "balls_remaining": 119 - i}
                    for i in range(4)
                ]
                ad.is_connected = True
                ad._running = True
                live_feed.adapter = ad
                live_feed.adapter_type = "REPLAY"
                live_feed.start()
                time.sleep(0.25)

            r_ing = client.post(
                "/api/live/ingest-commentary",
                json={
                    "text": (
                        "0.1 Starc to Sharma, FOUR! Cracked through covers.\n"
                        "0.2 Starc to Sharma, 1 run forced to deep third.\n"
                        "0.3 Starc to Kohli, OUT! Edged to slip."
                    ),
                    "target": 185,
                },
            )
            self.assertEqual(r_ing.status_code, 200)
            time.sleep(0.3)
            r_tl = client.get("/api/live/timeline")
            self.assertEqual(r_tl.status_code, 200)
            tl = r_tl.json()
            self.assertEqual(tl["timeline_mode"], "MANUAL")
            self.assertEqual(tl["total_balls"], 3)
            self.assertEqual([b["ball_seq"] for b in tl["timeline"]], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
