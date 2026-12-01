"""
Tests for PitchIQ Feed Adapters: Replay, Manual Scorer, and HTTP Poll
"""

import unittest
import asyncio
from pitchiq.engine.adapters import ReplayAdapter, ManualScorerAdapter, HttpPollAdapter

class TestFeedAdapters(unittest.TestCase):
    def test_manual_scorer_scoring(self):
        """Tests that manual scorer updates score arithmetic and legal balls accurately."""
        scorer = ManualScorerAdapter(match_id="TEST_01", target=150)
        asyncio.run(scorer.connect())

        # Ball 0.1: Single
        d1 = scorer.submit_ball(batter="V Kohli", bowler="JJ Bumrah", runs_batter=1)
        self.assertEqual(d1.current_score, 0) # score before delivery
        self.assertEqual(scorer.current_score, 1) # score after delivery
        self.assertEqual(scorer.over, 0)
        self.assertEqual(scorer.ball, 1)

        # Ball 0.2: Boundary Four
        d2 = scorer.submit_ball(batter="V Kohli", bowler="JJ Bumrah", runs_batter=4)
        self.assertEqual(scorer.current_score, 5)
        self.assertEqual(scorer.ball, 2)

        # Ball 0.3: Wide (extra run, does not advance legal ball count)
        d3 = scorer.submit_ball(batter="V Kohli", bowler="JJ Bumrah", runs_batter=0, extra_runs=1, extra_type="wide")
        self.assertEqual(scorer.current_score, 6)
        self.assertEqual(scorer.ball, 2) # ball count must stay at 2!

        # Ball 0.3: Wicket
        d4 = scorer.submit_ball(batter="V Kohli", bowler="JJ Bumrah", is_wicket=True, wicket_kind="bowled")
        self.assertEqual(scorer.wickets, 1)
        self.assertEqual(scorer.ball, 3)

        asyncio.run(scorer.close())

    def test_http_poll_adapter_validation(self):
        """Tests that HttpPollAdapter rejects invalid URLs."""
        adapter = HttpPollAdapter(endpoint_url="invalid_url")
        ok = asyncio.run(adapter.connect())
        self.assertFalse(ok)

        valid_adapter = HttpPollAdapter(endpoint_url="https://api.example.com/scores")
        ok_valid = asyncio.run(valid_adapter.connect())
        self.assertTrue(ok_valid)
        asyncio.run(valid_adapter.close())

    def test_live_match_scanner_discovery(self):
        """Tests that LiveMatchScanner separates LIVE discovery from SIMULATED_DEMO mode."""
        from pitchiq.engine.live_discovery import live_scanner
        # 1. Live discovery when unconfigured in .env
        live_res = asyncio.run(live_scanner.discover_live_matches_async(force_refresh=True))
        self.assertIn("status", live_res)
        self.assertIn("matches", live_res)
        if live_res["status"] == "UNCONFIGURED":
            self.assertEqual(len(live_res["matches"]), 0)
            self.assertIn("No live cricket provider credentials", live_res["message"])

        # 2. Simulated demo fixtures segregation
        demo_fixtures = live_scanner.get_simulated_demo_fixtures()
        self.assertEqual(len(demo_fixtures), 4)
        for df in demo_fixtures:
            self.assertEqual(df["badge"], "SIMULATED")
            self.assertTrue(df["is_simulated"])
            self.assertIn("simulation_notice", df)

    def test_continuous_learner_ledger(self):
        """Tests that ContinuousLearner ledger records adaptation entries and reports healthy status."""
        from pitchiq.models.continuous_learner import continuous_learner
        history = continuous_learner.get_adaptation_history()
        self.assertIsInstance(history, list)
        self.assertGreater(len(history), 0)
        latest = history[0]
        self.assertIn("status", latest)
        self.assertEqual(latest["status"], "HEALTHY & CALIBRATED")

    def test_adapter_registry_and_providers(self):
        """Tests AdapterRegistry health report and provider fallback."""
        from pitchiq.engine.adapters import adapter_registry, CricketDataOrgAdapter
        status = adapter_registry.get_status_report()
        self.assertGreaterEqual(len(status), 7)
        provider_ids = [s["provider_id"] for s in status]
        self.assertIn("CRICDATA", provider_ids)
        self.assertIn("SPORTMONKS", provider_ids)
        self.assertIn("CRICBUZZ", provider_ids)
        self.assertIn("ENTITY_SPORTS", provider_ids)
        self.assertIn("PUBLIC_RSS", provider_ids)
        self.assertIn("MANUAL", provider_ids)
        self.assertIn("REPLAY", provider_ids)

        # Verify safe behavior when API key is missing
        cric_ad = CricketDataOrgAdapter(api_key="")
        connected = asyncio.run(cric_ad.connect())
        self.assertFalse(connected)
        self.assertIn("not configured", cric_ad.last_error)

if __name__ == "__main__":
    unittest.main()
