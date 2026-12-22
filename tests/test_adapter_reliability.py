"""
Adapter reliability tests for PitchIQ (mocked HTTP / provider payloads).
Covers:
- Duplicate delivery events
- Reverse-chronological provider responses
- Missing deliveries (honest telemetry fraction < 1.0, no synthetic balls)
- Invalid timestamps
- Malformed JSON
- API timeouts
- HTTP 429 rate limiting
- Scorecard disagreement telemetry
- Reconnection and replay / since_seq resumption
"""

import asyncio
import io
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.engine.adapters import CricketDataOrgAdapter, HttpPollAdapter


class _FakeHttpResp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestAdapterReliability(unittest.TestCase):
    def test_01_duplicate_delivery_events_deduplicated(self):
        payload = {
            "match_id": "dup_01",
            "innings": 1,
            "over": 0,
            "ball": 1,
            "event_seq": 1,
            "striker": "Kohli",
            "bowler": "Starc",
            "runs_scored": 4,
        }
        adapter = HttpPollAdapter(
            endpoint_url="https://example.test/live",
            mock_client=lambda _url: payload,
        )
        d1 = adapter._extract_delivery(adapter._fetch_data())
        d2 = adapter._extract_delivery(adapter._fetch_data())
        self.assertIsNotNone(d1)
        self.assertIsNotNone(d2)
        self.assertEqual(d1.event_id, d2.event_id)

        # Simulate stream deduplication tracking via seen_events
        emitted = []
        for d in (d1, d2):
            if d.event_id not in adapter.seen_events:
                adapter.seen_events.add(d.event_id)
                emitted.append(d)
        self.assertEqual(len(emitted), 1)

    def test_02_reverse_chronological_provider_response_sorted(self):
        reverse_payload = {
            "status": "success",
            "data": {
                "matchType": "t20",
                "bbb": [
                    {"inning": 1, "over": 0, "ball": 3, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 6},
                    {"inning": 1, "over": 0, "ball": 2, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 1},
                    {"inning": 1, "over": 0, "ball": 1, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 0},
                ],
            },
        }
        adapter = CricketDataOrgAdapter(
            api_key="test-key",
            mock_client=lambda _ep, _p: reverse_payload,
        )
        deliveries = asyncio.run(adapter.fetch_ball_by_ball("match_rev"))
        self.assertEqual([(d.over, d.ball, d.ball_seq) for d in deliveries], [(0, 1, 1), (0, 2, 2), (0, 3, 3)])

    def test_03_missing_deliveries_reported_honestly_without_synthetic_fill(self):
        # Balls 1 and 4 only (balls 2 and 3 missing from feed)
        gap_payload = {
            "status": "success",
            "data": {
                "matchType": "t20",
                "bbb": [
                    {"inning": 1, "over": 0, "ball": 1, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 1},
                    {"inning": 1, "over": 0, "ball": 4, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 4},
                ],
            },
        }
        adapter = CricketDataOrgAdapter(api_key="test-key", mock_client=lambda _ep, _p: gap_payload)
        deliveries = asyncio.run(adapter.fetch_ball_by_ball("match_gap"))
        self.assertEqual(len(deliveries), 2, "Must not invent synthetic balls for missing deliveries")
        telemetry = adapter.get_match_telemetry()["cric_match_gap"]
        self.assertEqual(telemetry["balls_delivered"], 2)
        self.assertEqual(telemetry["expected_balls"], 4)
        self.assertEqual(telemetry["fraction_balls_delivered"], 0.5)

    def test_04_invalid_timestamp_and_malformed_json_timeout_rate_limit(self):
        adapter = CricketDataOrgAdapter(api_key="test-key")

        # Malformed JSON
        with patch("urllib.request.urlopen", return_value=_FakeHttpResp(b"{not-valid-json")):
            res = adapter._http_get("match_bbb", {"id": "1"})
        self.assertIsNone(res)
        self.assertTrue(adapter.last_error)

        # API Timeout
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            res = adapter._http_get("match_bbb", {"id": "1"})
        self.assertIsNone(res)
        self.assertIn("timed out", adapter.last_error.lower())

        # HTTP 429 Rate Limit
        http_429 = urllib.error.HTTPError(
            url="https://api.cricapi.com/v1/match_bbb",
            code=429,
            msg="Too Many Requests",
            hdrs=None,
            fp=io.BytesIO(b"rate limited"),
        )
        with patch("urllib.request.urlopen", side_effect=http_429):
            res = adapter._http_get("match_bbb", {"id": "1"})
        self.assertIsNone(res)
        self.assertIn("429", adapter.last_error)

        # Invalid timestamp in payload does not crash extraction
        poll = HttpPollAdapter(endpoint_url="https://example.test/live")
        d = poll._extract_delivery({"match_id": "m1", "over": 0, "ball": 1, "timestamp": "not-a-date"})
        self.assertIsNotNone(d)
        self.assertIsInstance(d.timestamp, float)

    def test_05_scorecard_disagreement_and_reconnection_replay(self):
        # Delivered balls sum to 5 runs / 0 wkts, while scorecard claims 20 runs / 1 wkt
        disagree_payload = {
            "status": "success",
            "data": {
                "matchType": "t20",
                "totalRuns": 20,
                "totalWickets": 1,
                "bbb": [
                    {"inning": 1, "over": 0, "ball": 1, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 1},
                    {"inning": 1, "over": 0, "ball": 2, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 4},
                ],
            },
        }
        adapter = CricketDataOrgAdapter(api_key="test-key", mock_client=lambda _ep, _p: disagree_payload)
        asyncio.run(adapter.connect())
        first_batch = asyncio.run(adapter.fetch_ball_by_ball("match_sc", since_seq=0))
        self.assertEqual(len(first_batch), 2)
        telemetry = adapter.get_match_telemetry()["cric_match_sc"]
        self.assertEqual(telemetry["scorecard_mismatches"], 1)

        # Disconnect & reconnect -> since_seq=2 replays only newer deliveries
        asyncio.run(adapter.close())
        self.assertFalse(adapter.is_connected)
        reconnected = asyncio.run(adapter.connect())
        self.assertTrue(reconnected)
        disagree_payload["data"]["bbb"].append(
            {"inning": 1, "over": 0, "ball": 3, "batsman": {"name": "A"}, "bowler": {"name": "B"}, "runs": 2}
        )
        resumed = asyncio.run(adapter.fetch_ball_by_ball("match_sc", since_seq=2))
        self.assertEqual(len(resumed), 1)
        self.assertEqual(resumed[0].ball_seq, 3)


if __name__ == "__main__":
    unittest.main()
