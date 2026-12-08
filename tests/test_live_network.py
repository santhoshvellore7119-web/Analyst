"""
PitchIQ Mode B: Live Network Integration Test Suite
Executes real network requests against external cricket APIs (CricketData.org / RapidAPI Cricbuzz).

Requirements:
- Set CRICAPI_KEY in .env for CricketData.org live calls.
- Set RAPIDAPI_KEY in .env for RapidAPI Cricbuzz live calls.

When credentials are not present, tests skip cleanly with informative guidance.
"""

import os
import unittest
import asyncio
from typing import Optional

from pitchiq.engine.adapters import (
    CricketDataOrgAdapter,
    RapidApiCricbuzzAdapter,
    adapter_registry
)
from pitchiq.engine.live_feed import LiveFeedManager, OperatingMode
from pitchiq.engine.live_discovery import live_scanner


class TestLiveNetworkIntegration(unittest.TestCase):
    """
    Mode B Live Network Integration Tests.
    Executes actual live calls against production cricket endpoints.
    """

    @classmethod
    def setUpClass(cls):
        cls.cricapi_key = os.getenv("CRICAPI_KEY", "").strip()
        cls.rapidapi_key = os.getenv("RAPIDAPI_KEY", "").strip()

    def test_01_cricdata_live_discovery_and_details(self):
        """Tests live discovery, match details, scorecard, and delivery retrieval via CricketData.org."""
        if not self.cricapi_key:
            raise unittest.SkipTest(
                "CRICAPI_KEY not configured in .env. "
                "Mode B CricketData.org live network test skipped."
            )

        adapter = CricketDataOrgAdapter(api_key=self.cricapi_key)
        connected = asyncio.run(adapter.connect())
        self.assertTrue(connected, "Failed to connect to CricketData.org live endpoint.")

        # 1. Discover live matches
        matches = asyncio.run(adapter.discover_live_matches())
        self.assertIsInstance(matches, list)

        if not matches:
            print("Notice: No live cricket matches currently in progress on CricketData.org.")
            return

        target_match = matches[0]
        self.assertTrue(target_match.match_id.startswith("cric_"))
        self.assertIn(target_match.format, ["T20", "ODI", "TEST"])

        # 2. Fetch match metadata
        details = asyncio.run(adapter.fetch_match_details(target_match.match_id))
        self.assertIsNotNone(details)
        self.assertEqual(details.provider, "CRICDATA")

        # 3. Fetch scorecard
        scorecard = asyncio.run(adapter.fetch_scorecard(target_match.match_id))
        self.assertIsNotNone(scorecard)

        # 4. Fetch ball-by-ball commentary (honest check)
        deliveries = asyncio.run(adapter.fetch_ball_by_ball(target_match.match_id, since_seq=0))
        self.assertIsInstance(deliveries, list)
        for d in deliveries:
            self.assertEqual(d.provider, "CRICDATA")
            self.assertIsNotNone(d.event_id)

    def test_02_cricbuzz_live_discovery_and_commentary(self):
        """Tests live discovery, match metadata, and commentary retrieval via RapidAPI Cricbuzz."""
        if not self.rapidapi_key:
            raise unittest.SkipTest(
                "RAPIDAPI_KEY not configured in .env. "
                "Mode B RapidAPI Cricbuzz live network test skipped."
            )

        adapter = RapidApiCricbuzzAdapter(api_key=self.rapidapi_key)
        connected = asyncio.run(adapter.connect())
        self.assertTrue(connected, "Failed to connect to RapidAPI Cricbuzz live endpoint.")

        # 1. Discover live matches
        matches = asyncio.run(adapter.discover_live_matches())
        self.assertIsInstance(matches, list)

        if not matches:
            print("Notice: No live cricket matches currently in progress on RapidAPI Cricbuzz.")
            return

        target_match = matches[0]
        self.assertTrue(target_match.match_id.startswith("cricbuzz_"))

        # 2. Fetch match commentary & deliveries
        deliveries = asyncio.run(adapter.fetch_ball_by_ball(target_match.match_id, since_seq=0))
        self.assertIsInstance(deliveries, list)
        for d in deliveries:
            self.assertEqual(d.provider, "CRICBUZZ")
            # Cricbuzz commentary does not include radar speed
            self.assertIsNone(d.speed_kmh, "Live Cricbuzz delivery speed must be null without radar telemetry.")

    def test_03_live_scanner_unconfigured_or_live_discovery(self):
        """Verifies LiveMatchScanner honesty: returns UNCONFIGURED or genuine live matches."""
        has_keys = bool(self.cricapi_key or self.rapidapi_key)
        res = asyncio.run(live_scanner.discover_live_matches_async(force_refresh=True))
        self.assertIn("status", res)
        self.assertIn("matches", res)

        if not has_keys:
            self.assertEqual(res["status"], "UNCONFIGURED")
            self.assertEqual(len(res["matches"]), 0)
        else:
            self.assertIn(res["status"], ["CONNECTED", "EMPTY", "ERROR"])

    def test_04_live_match_connection_workflow(self):
        """Tests 8-step live match connection workflow against a real live match if available."""
        if not (self.cricapi_key or self.rapidapi_key):
            raise unittest.SkipTest("No provider API keys configured in .env for live connection test.")

        provider = "CRICDATA" if self.cricapi_key else "CRICBUZZ"
        adapter = adapter_registry.get_adapter(provider)
        matches = asyncio.run(adapter.discover_live_matches())
        if not matches:
            raise unittest.SkipTest(f"No active live matches found on {provider} to test live connection.")

        target = matches[0]
        mgr = LiveFeedManager()
        res = asyncio.run(mgr.connect_live_match(provider, target.match_id))
        mgr.stop()

        self.assertTrue(res["success"])
        self.assertEqual(res["operating_mode"], "REAL_LIVE")
        self.assertEqual(res["provenance_badge"], "LIVE")
        self.assertIn("match_info", res)
        self.assertIn("state", res)


if __name__ == "__main__":
    unittest.main()
