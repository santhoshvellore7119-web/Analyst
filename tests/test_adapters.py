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

if __name__ == "__main__":
    unittest.main()
