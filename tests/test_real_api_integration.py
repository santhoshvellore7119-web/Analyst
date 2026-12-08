"""
Comprehensive integration tests for PitchIQ Real-World Cricket API Adapters:
1. CricketDataOrgAdapter (CricAPI / CricketData.org)
2. RapidApiCricbuzzAdapter (RapidAPI Cricbuzz)
3. HttpPollAdapter (Generic REST score polling)
4. LiveFeedManager operating modes and honest provenance badging
5. Optional live network test (skipped when API key is not configured in .env)
"""

import unittest
import json
import os
import time
import asyncio
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional

from pitchiq.engine.adapters import (
    CricketDataOrgAdapter,
    SportmonksAdapter,
    RapidApiCricbuzzAdapter,
    EntitySportsAdapter,
    CricinfoRssAdapter,
    HttpPollAdapter,
    ReplayAdapter,
    ManualScorerAdapter,
    adapter_registry
)
from pitchiq.engine.recorder import FeedRecorder, feed_recorder
from pitchiq.engine.live_feed import LiveFeedManager, OperatingMode
from pitchiq.data.schema import CanonicalDelivery, CanonicalMatch

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


def load_fixture(filename: str) -> Dict[str, Any]:
    with open(os.path.join(FIXTURES_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


class TestRealApiIntegration(unittest.TestCase):

    def setUp(self):
        self._tmp_rec_dir = tempfile.TemporaryDirectory()
        self._orig_rec_dir = feed_recorder.base_dir
        feed_recorder.base_dir = self._tmp_rec_dir.name
        self.cricdata_matches_json = load_fixture("cricdata_current_matches.json")
        self.cricdata_info_json = load_fixture("cricdata_match_info.json")
        self.cricdata_bbb_json = load_fixture("cricdata_match_bbb.json")
        self.cricdata_scorecard_json = load_fixture("cricdata_scorecard.json")
        self.cricbuzz_matches_json = load_fixture("cricbuzz_matches.json")
        self.cricbuzz_comm_json = load_fixture("cricbuzz_comm.json")
        self.generic_poll_json = load_fixture("generic_score_poll.json")

    def tearDown(self):
        feed_recorder.base_dir = self._orig_rec_dir
        self._tmp_rec_dir.cleanup()

    def test_01_cricdata_discovery_and_parsing(self):
        """Verifies CricketDataOrgAdapter parses currentMatches payload into CanonicalMatch."""
        def mock_client(endpoint: str, params: Dict[str, str]):
            if endpoint == "currentMatches":
                return self.cricdata_matches_json
            return None

        adapter = CricketDataOrgAdapter(api_key="TEST_KEY", mock_client=mock_client)
        connected = asyncio.run(adapter.connect())
        self.assertTrue(connected)

        matches = asyncio.run(adapter.discover_live_matches())
        self.assertEqual(len(matches), 2)

        m1 = matches[0]
        self.assertEqual(m1.match_id, "cric_cric_t20_001")
        self.assertEqual(m1.format, "T20")
        self.assertEqual(m1.team1, "India")
        self.assertEqual(m1.team2, "Australia")
        self.assertIn("Melbourne", m1.venue)
        self.assertEqual(m1.match_status, "LIVE")

        m2 = matches[1]
        self.assertEqual(m2.match_id, "cric_cric_odi_002")
        self.assertEqual(m2.format, "ODI")
        self.assertEqual(m2.team1, "England")
        self.assertEqual(m2.team2, "South Africa")

    def test_02_cricdata_ball_by_ball_and_deduplication(self):
        """Verifies CricketDataOrgAdapter extracts genuine deliveries and handles bbbEnabled."""
        def mock_client(endpoint: str, params: Dict[str, str]):
            if endpoint == "match_bbb":
                mid = params.get("id", "")
                if "t20_001" in mid:
                    return self.cricdata_bbb_json
                return {"status": "success", "data": {"bbb": []}}
            return None

        adapter = CricketDataOrgAdapter(api_key="TEST_KEY", mock_client=mock_client)
        asyncio.run(adapter.connect())

        deliveries = asyncio.run(adapter.fetch_ball_by_ball("cric_t20_001", since_seq=0))
        self.assertEqual(len(deliveries), 5)

        # Delivery 1: Dot ball
        d1 = deliveries[0]
        self.assertEqual(d1.batter, "Rohit Sharma")
        self.assertEqual(d1.bowler, "Mitchell Starc")
        self.assertEqual(d1.runs_batter, 0)
        self.assertTrue(d1.is_legal)
        self.assertEqual(d1.speed_kmh, 144.5)
        self.assertIsNotNone(d1.event_id)

        # Delivery 3: Wide ball
        d3 = deliveries[2]
        self.assertFalse(d3.is_legal)
        self.assertEqual(d3.extra_type, "wide")
        self.assertEqual(d3.runs_extras, 1)

        # Delivery 5: Wicket
        d5 = deliveries[4]
        self.assertTrue(d5.is_wicket)
        self.assertEqual(d5.wicket_kind, "bowled")
        self.assertEqual(d5.dismissed_player, "Shubman Gill")

        # Incremental fetch with since_seq
        incremental = asyncio.run(adapter.fetch_ball_by_ball("cric_t20_001", since_seq=3))
        self.assertEqual(len(incremental), 2)
        self.assertEqual(incremental[0].ball_seq, 4)
        self.assertEqual(incremental[1].ball_seq, 5)

        # Honesty check on match without bbb commentary enabled
        no_bbb_delivs = asyncio.run(adapter.fetch_ball_by_ball("cric_odi_002", since_seq=0))
        self.assertEqual(len(no_bbb_delivs), 0, "When bbb is unavailable, must return [] without fabricating events")

    def test_03_cricbuzz_discovery_and_comm_parsing(self):
        """Verifies RapidApiCricbuzzAdapter discovers matches and parses commentary."""
        def mock_client(endpoint: str, params: Optional[Dict[str, str]] = None):
            if "live" in endpoint:
                return self.cricbuzz_matches_json
            if "comm" in endpoint:
                return self.cricbuzz_comm_json
            return None

        adapter = RapidApiCricbuzzAdapter(api_key="TEST_RAPID_KEY", mock_client=mock_client)
        connected = asyncio.run(adapter.connect())
        self.assertTrue(connected)

        matches = asyncio.run(adapter.discover_live_matches())
        self.assertGreaterEqual(len(matches), 1)
        m = matches[0]
        self.assertEqual(m.provider, "CRICBUZZ")
        self.assertEqual(m.team1, "India")
        self.assertEqual(m.team2, "Australia")
        self.assertIn("Melbourne", m.venue)

        deliveries = asyncio.run(adapter.fetch_ball_by_ball("cricbuzz_8801", since_seq=0))
        self.assertEqual(len(deliveries), 4)

        # Cricbuzz commentary was reversed to chronological order
        # Earliest ball in fixture was ball 16.3 (Wicket)
        wkt_ball = deliveries[0]
        self.assertEqual(wkt_ball.over, 16)
        self.assertEqual(wkt_ball.ball, 3)
        self.assertTrue(wkt_ball.is_wicket)
        self.assertEqual(wkt_ball.batter, "Suryakumar Yadav")
        self.assertIsNone(wkt_ball.speed_kmh, "Cricbuzz commentary lacks radar speed; must be None honestly")

        # Latest ball in fixture was ball 16.6 (SIX)
        six_ball = deliveries[3]
        self.assertEqual(six_ball.over, 16)
        self.assertEqual(six_ball.ball, 6)
        self.assertEqual(six_ball.runs_batter, 6)
        self.assertEqual(six_ball.batter, "Hardik Pandya")

    def test_04_http_poll_adapter_parsing_and_deduplication(self):
        """Verifies HttpPollAdapter maps arbitrary REST score payloads to CanonicalDelivery."""
        def mock_client(url: str):
            return self.generic_poll_json

        field_mapping = {
            "match_id": "match_id",
            "striker": "striker",
            "bowler": "bowler",
            "runs_scored": "runs_scored",
            "extras": "extras",
            "over": "over",
            "ball": "ball"
        }
        adapter = HttpPollAdapter(
            endpoint_url="https://api.example.com/live_feed",
            poll_interval=1.0,
            field_mapping=field_mapping,
            mock_client=mock_client
        )
        connected = asyncio.run(adapter.connect())
        self.assertTrue(connected)

        delivery = adapter._extract_delivery(self.generic_poll_json)
        self.assertIsNotNone(delivery)
        self.assertEqual(delivery.match_id, "generic_live_99")
        self.assertEqual(delivery.batter, "Jos Buttler")
        self.assertEqual(delivery.bowler, "Shaheen Afridi")
        self.assertEqual(delivery.runs_batter, 4)
        self.assertEqual(delivery.over, 5)
        self.assertEqual(delivery.ball, 3)
        self.assertTrue(delivery.is_legal)

    def test_05_live_feed_manager_operating_modes_and_provenance(self):
        """Verifies explicit operating modes and provenance badges in LiveFeedManager."""
        mgr = LiveFeedManager()

        # 1. Default Mode: HISTORICAL_REPLAY
        snap = mgr.get_current_snapshot()
        self.assertEqual(snap["operating_mode"], "HISTORICAL_REPLAY")
        self.assertEqual(snap["provenance_badge"], "REPLAY")

        # 2. Switch to MANUAL_LIVE
        asyncio.run(mgr.switch_adapter("MANUAL"))
        snap_manual = mgr.get_current_snapshot()
        self.assertEqual(snap_manual["operating_mode"], "MANUAL_LIVE")
        self.assertEqual(snap_manual["provenance_badge"], "MANUAL")
        self.assertEqual(snap_manual["connection_status"], "CONNECTED")

        # 3. Switch to REAL_LIVE (with unconfigured key -> explicit error, not silent fallback)
        asyncio.run(mgr.switch_adapter("REAL_LIVE", provider_id="CRICDATA"))
        snap_live = mgr.get_current_snapshot()
        self.assertEqual(snap_live["operating_mode"], "REAL_LIVE")
        self.assertEqual(snap_live["provenance_badge"], "LIVE")
        if not os.getenv("CRICAPI_KEY"):
            self.assertEqual(snap_live["connection_status"], "DISCONNECTED")
            self.assertIsNotNone(snap_live["last_error"])

    def test_06_live_feed_analytics_honest_inputs(self):
        """Verifies live feed analytics pipeline uses genuine inputs and marks missing speed UNAVAILABLE."""
        mgr = LiveFeedManager()
        mgr.current_venue = "Melbourne Cricket Ground"

        # Delivery without speed measurement
        d_no_speed = CanonicalDelivery(
            match_id="live_test_01",
            format="T20",
            innings=1,
            over=2,
            ball=3,
            batter="V Kohli",
            bowler="PJ Cummins",
            runs_batter=1,
            speed_kmh=None
        )
        packet1 = asyncio.run(mgr.process_delivery(d_no_speed))
        self.assertEqual(packet1["ball_tracking"]["status"], "UNAVAILABLE")
        self.assertEqual(packet1["ball_tracking"]["badge"], "UNAVAILABLE")
        self.assertEqual(packet1["field_analysis"]["tracking_source"], "THEORETICAL_MODEL")

        # Delivery with radar speed measurement
        d_with_speed = CanonicalDelivery(
            match_id="live_test_01",
            format="T20",
            innings=1,
            over=2,
            ball=4,
            batter="V Kohli",
            bowler="PJ Cummins",
            runs_batter=0,
            speed_kmh=142.5
        )
        packet2 = asyncio.run(mgr.process_delivery(d_with_speed))
        self.assertEqual(packet2["ball_tracking"]["telemetry_source"], "RADAR_TELEMETRY")
        self.assertTrue(packet2["ball_tracking"]["is_simulated"])
        self.assertEqual(packet2["ball_tracking"]["badge"], "SIMULATED")

    def test_07_live_network_optional(self):
        """Optional live test querying external CricketData.org API when CRICAPI_KEY is configured."""
        key = os.getenv("CRICAPI_KEY", "")
        if not key:
            raise unittest.SkipTest("CRICAPI_KEY not configured in .env - skipping external live network call.")

        adapter = CricketDataOrgAdapter(api_key=key)
        connected = asyncio.run(adapter.connect())
        self.assertTrue(connected)
        matches = asyncio.run(adapter.discover_live_matches())
        self.assertIsInstance(matches, list)

    def test_08_connect_live_match_8_step_workflow(self):
        """Verifies the genuine 8-step live match connection workflow in LiveFeedManager."""
        def mock_client(endpoint: str, params: Optional[Dict[str, str]] = None):
            if endpoint == "match_info":
                return self.cricdata_info_json
            elif endpoint == "match_scorecard":
                return self.cricdata_scorecard_json
            elif endpoint == "match_bbb":
                return self.cricdata_bbb_json
            return None

        orig_cricdata = adapter_registry.get_adapter("CRICDATA")
        mock_adapter = CricketDataOrgAdapter(api_key="TEST_8STEP_KEY", mock_client=mock_client)
        adapter_registry.register_adapter("CRICDATA", mock_adapter)

        mgr = LiveFeedManager()
        broadcasted_packets = []

        async def capture_broadcast(packet: Dict[str, Any]):
            broadcasted_packets.append(packet)

        mgr.broadcast = capture_broadcast

        async def run_connect():
            res = await mgr.connect_live_match("CRICDATA", "cric_t20_001")
            mgr.stop()
            return res

        try:
            result = asyncio.run(run_connect())
        finally:
            if orig_cricdata is not None:
                adapter_registry.register_adapter("CRICDATA", orig_cricdata)

        # Step 1 & 2: Provider selection and connection
        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "CONNECTED")
        self.assertEqual(result["operating_mode"], "REAL_LIVE")
        self.assertEqual(result["provenance_badge"], "LIVE")

        # Step 3: Match metadata verification
        self.assertEqual(mgr.current_format, "T20")
        self.assertEqual(mgr.current_venue, "Melbourne Cricket Ground, Melbourne")
        self.assertEqual(result["match_info"]["team1"], "India")
        self.assertEqual(result["match_info"]["team2"], "Australia")

        # Step 5 & 6: Ball history ingestion and StateManager replay
        self.assertEqual(result["telemetry_mode"], "BALL_BY_BALL")
        self.assertEqual(result["history_balls_ingested"], 5)
        self.assertIsNotNone(mgr.state_mgr)
        self.assertEqual(mgr.state_mgr.wickets, 1) # Ball 5 was a wicket

        # Step 8: MATCH_CONNECTED packet broadcasted to clients
        connected_pkts = [p for p in broadcasted_packets if p.get("type") == "MATCH_CONNECTED"]
        self.assertGreaterEqual(len(connected_pkts), 1)
        pkt = connected_pkts[0]
        self.assertEqual(pkt["operating_mode"], "REAL_LIVE")
        self.assertEqual(pkt["provenance_badge"], "LIVE")
        self.assertEqual(pkt["match_id"], "cric_t20_001")
        self.assertIn("state", pkt)
        self.assertIn("match_info", pkt)

    def test_09_stream_recovery_after_temporary_failure(self):
        """Verifies LiveFeedManager loop recovers after transient network error without crash."""
        class FlakyAdapter(CricketDataOrgAdapter):
            def __init__(self):
                super().__init__(api_key="TEST_FLAKY")
                self.calls = 0

            async def stream(self, match_id=None):
                self.calls += 1
                if self.calls == 1:
                    raise ConnectionResetError("Temporary 503 Provider Gateway Timeout")
                # Recovery delivery on subsequent call
                yield CanonicalDelivery(
                    match_id="live_recover_01",
                    format="T20",
                    innings=1,
                    over=1,
                    ball=1,
                    batter="V Kohli",
                    bowler="PJ Cummins",
                    runs_batter=1
                )

        flaky = FlakyAdapter()
        mgr = LiveFeedManager()
        mgr.adapter = flaky
        mgr.operating_mode = OperatingMode.REAL_LIVE
        mgr.provenance_badge = "LIVE"

        status_packets = []
        delivery_packets = []

        async def capture_broadcast(packet: Dict[str, Any]):
            if packet.get("type") == "FEED_STATUS":
                status_packets.append(packet)
            elif packet.get("type") == "LIVE_DELIVERY":
                delivery_packets.append(packet)

        mgr.broadcast = capture_broadcast

        async def run_recovery_test():
            # Start loop
            mgr.start()
            # Give it time to hit the error, enter RECONNECTING, sleep, and yield recovery delivery
            for _ in range(25):
                if delivery_packets:
                    break
                await asyncio.sleep(0.2)
            mgr.stop()

        asyncio.run(run_recovery_test())

        # Verify error transition occurred
        reconnecting_pkts = [p for p in status_packets if p.get("connection_status") == "RECONNECTING"]
        self.assertGreaterEqual(len(reconnecting_pkts), 1)
        self.assertIn("Stream error", reconnecting_pkts[0].get("error", ""))

        # Verify stream recovered and processed delivery
        self.assertGreaterEqual(len(delivery_packets), 1)
        self.assertEqual(delivery_packets[0]["delivery"]["batter"], "V Kohli")
        self.assertEqual(delivery_packets[0]["delivery"]["runs_batter"], 1)

    def test_10_sportmonks_full_adapter_and_telemetry(self):
        """Verifies SportmonksAdapter discovery, details, scorecard, balls, and telemetry logging."""
        def mock_client(endpoint: str, params: Optional[Dict[str, str]] = None):
            if endpoint == "livescores":
                return {
                    "data": [
                        {
                            "id": 9101,
                            "type": "T20I",
                            "round": "World Cup Semi-Final",
                            "starting_at": "2026-03-04T14:00:00Z",
                            "status": "1st Innings",
                            "localteam": {"name": "India"},
                            "visitorteam": {"name": "England"},
                            "venue": {"name": "Wankhede Stadium"},
                        }
                    ]
                }
            if endpoint == "fixtures/9101":
                return {
                    "data": {
                        "id": 9101,
                        "type": "T20I",
                        "round": "World Cup Semi-Final",
                        "starting_at": "2026-03-04T14:00:00Z",
                        "status": "1st Innings",
                        "localteam": {"name": "India"},
                        "visitorteam": {"name": "England"},
                        "venue": {"name": "Wankhede Stadium"},
                        "scoreboards": [{"scoreboard": "S1", "total": 12, "wickets": 1, "overs": 0.2}],
                        "balls": [
                            {
                                "id": 1,
                                "scoreboard": "S1",
                                "ball": 0.1,
                                "score": {"runs": 4, "noball": False, "bye": False, "leg_bye": False, "is_wicket": False},
                                "batsman": {"fullname": "V Kohli"},
                                "bowler": {"fullname": "JC Archer"},
                                "non_striker": {"fullname": "RG Sharma"},
                                "speed": 145.2,
                            },
                            {
                                "id": 2,
                                "scoreboard": "S1",
                                "ball": 0.2,
                                "score": {"runs": 0, "noball": False, "bye": False, "leg_bye": False, "is_wicket": True},
                                "batsman": {"fullname": "V Kohli"},
                                "bowler": {"fullname": "JC Archer"},
                                "non_striker": {"fullname": "RG Sharma"},
                                "speed": 146.8,
                            },
                        ],
                    }
                }
            return None

        adapter = SportmonksAdapter(api_token="SM_TEST_TOKEN", mock_client=mock_client)
        self.assertTrue(asyncio.run(adapter.connect()))

        matches = asyncio.run(adapter.discover_live_matches())
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].match_id, "sm_9101")
        self.assertEqual(matches[0].team1, "India")

        details = asyncio.run(adapter.fetch_match_details("sm_9101"))
        self.assertIsNotNone(details)
        self.assertEqual(details.venue, "Wankhede Stadium")

        scorecard = asyncio.run(adapter.fetch_scorecard("sm_9101"))
        self.assertIsNotNone(scorecard)
        self.assertIn("scoreboards", scorecard)

        deliveries = asyncio.run(adapter.fetch_ball_by_ball("sm_9101", since_seq=0))
        self.assertEqual(len(deliveries), 2)
        self.assertEqual(deliveries[0].runs_batter, 4)
        self.assertEqual(deliveries[0].speed_kmh, 145.2)
        self.assertTrue(deliveries[1].is_wicket)

        tel = adapter.get_match_telemetry().get("sm_9101")
        self.assertIsNotNone(tel)
        self.assertEqual(tel["balls_delivered"], 2)
        self.assertAlmostEqual(tel["fraction_balls_delivered"], 1.0, places=3)
        self.assertGreaterEqual(tel["delay_p95_ms"], 0.0)
        # Delivered runs = 4, scoreboard total = 12 -> 1 mismatch logged
        self.assertEqual(tel["scorecard_mismatches"], 1)

    def test_11_recorder_default_on_and_compare_providers(self):
        """Verifies FeedRecorder defaults enabled=True and compare_providers summarizes JSONL logs."""
        orig = os.environ.pop("RECORD_LIVE_FEEDS", None)
        try:
            rec = FeedRecorder(base_dir=self._tmp_rec_dir.name)
            self.assertTrue(rec.enabled)
        finally:
            if orig is not None:
                os.environ["RECORD_LIVE_FEEDS"] = orig

        from scripts.compare_providers import summarize_recordings, format_table
        adapter = CricketDataOrgAdapter(
            api_key="TEST_KEY",
            mock_client=lambda ep, params: self.cricdata_bbb_json if ep == "match_bbb" else None,
        )
        asyncio.run(adapter.connect())
        asyncio.run(adapter.fetch_ball_by_ball("cric_t20_001"))

        summary = summarize_recordings(Path(self._tmp_rec_dir.name))
        self.assertIn("CRICDATA", summary)
        self.assertGreaterEqual(summary["CRICDATA"]["deliveries"], 5)
        self.assertIsNotNone(summary["CRICDATA"]["delay_p95_ms"])
        table = format_table(summary)
        self.assertIn("CRICDATA", table)

    def test_12_live_status_endpoint_and_staleness_warning(self):
        """Verifies /api/live/status returns freshness age and stale_warning when age > 60s."""
        from fastapi.testclient import TestClient
        from pitchiq.api.server import app, live_feed

        client = TestClient(app)
        resp = client.get("/api/live/status")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        for key in ("source", "operating_mode", "provenance_badge", "is_stale", "providers"):
            self.assertIn(key, body)

        orig_ts = live_feed.last_event_timestamp
        try:
            live_feed.last_event_timestamp = time.time() - 125.0
            stale_resp = client.get("/api/live/status").json()
            self.assertTrue(stale_resp["is_stale"])
            self.assertIsNotNone(stale_resp["stale_warning"])
            self.assertGreater(stale_resp["last_update_age_s"], 60.0)
        finally:
            live_feed.last_event_timestamp = orig_ts

    def test_13_cricinfo_rss_entity_sports_and_commentary_ingest(self):
        """Verifies zero-key CricinfoRssAdapter, EntitySportsAdapter, and /api/live/ingest-commentary."""
        sample_xml = """<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0"><channel><title>Cricinfo Live Scores</title>
<item>
  <title>New Zealand 307/5 &amp; 356/10 v India 246/10 &amp; 150/1 *</title>
  <link>http://www.cricinfo.com/ci/engine/match/1539443.html?CMP=OTC-RSS</link>
  <guid>http://www.cricinfo.com/ci/engine/match/1539443.html</guid>
</item>
</channel></rss>"""
        rss = CricinfoRssAdapter(mock_xml=sample_xml)
        asyncio.run(rss.connect())
        rss_matches = asyncio.run(rss.discover_live_matches())
        self.assertEqual(len(rss_matches), 1)
        self.assertEqual(rss_matches[0].match_id, "rss_1539443")
        self.assertEqual(rss_matches[0].team1, "New Zealand")
        self.assertEqual(rss_matches[0].team2, "India")
        sc = asyncio.run(rss.fetch_scorecard("rss_1539443"))
        self.assertEqual(sc["totals"]["R"], 150)
        self.assertEqual(sc["totals"]["W"], 1)

        def ent_mock(endpoint: str, params=None):
            if endpoint == "matches":
                return {"status": "ok", "response": {"items": [{"match_id": 7711, "format_str": "T20", "competition": {"title": "IPL"}, "venue": {"name": "Wankhede"}, "teama": {"name": "MI"}, "teamb": {"name": "CSK"}}]}}
            if "commentary" in endpoint:
                return {"status": "ok", "response": {"commentaries": [{"event": "ball", "innings": 1, "over": 4, "ball": 2, "run": 4, "batsman_name": "V Kohli", "bowler_name": "JJ Bumrah", "commentary": "Bumrah to Kohli, FOUR! Slashed wide past backward point"}]}}
            return None

        ent = EntitySportsAdapter(api_token="ENT_TEST", mock_client=ent_mock)
        asyncio.run(ent.connect())
        ent_matches = asyncio.run(ent.discover_live_matches())
        self.assertEqual(ent_matches[0].match_id, "ent_7711")
        ent_balls = asyncio.run(ent.fetch_ball_by_ball("ent_7711"))
        self.assertEqual(len(ent_balls), 1)
        self.assertEqual(ent_balls[0].runs_batter, 4)
        self.assertEqual(ent_balls[0].shot_zone, "Backward Point")

        from fastapi.testclient import TestClient
        from pitchiq.api.server import app
        client = TestClient(app)
        res = client.post("/api/live/ingest-commentary", json={
            "text": "14.3 Bumrah to Kohli, FOUR! Driven firmly through extra cover",
            "target": 185,
        })
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["provenance_badge"], "FROM_COMMENTARY")
        self.assertEqual(body["lines_processed"], 1)
        pkt = body["latest_packet"]
        self.assertEqual(pkt["delivery"]["runs_batter"], 4)
        self.assertEqual(pkt["commentary_intel"]["shot_zone"], "Extra Cover")
        self.assertIn("win_probability", pkt["simulation"])

    def test_14_provider_status_innings_and_metadata_fidelity(self):
        """Verifies fixes for Sportmonks status, Entity Sports chase innings, and CricketData style/format."""
        # 1. Sportmonks must not classify FINISHED/ABAN/NS as LIVE
        def sm_mock(endpoint: str, params=None):
            if endpoint == "livescores":
                return {
                    "data": [
                        {"id": 1, "status": "1st Innings", "type": "T20", "localteam": {"name": "A"}, "visitorteam": {"name": "B"}},
                        {"id": 2, "status": "Finished", "type": "ODI", "localteam": {"name": "C"}, "visitorteam": {"name": "D"}},
                        {"id": 3, "status": "NS", "type": "TEST", "localteam": {"name": "E"}, "visitorteam": {"name": "F"}},
                        {"id": 4, "status": "Aban.", "type": "T20", "localteam": {"name": "G"}, "visitorteam": {"name": "H"}},
                    ]
                }
            return None

        sm = SportmonksAdapter(api_token="SM_KEY", mock_client=sm_mock)
        asyncio.run(sm.connect())
        sm_matches = asyncio.run(sm.discover_live_matches())
        by_id = {m.match_id: m.match_status for m in sm_matches}
        self.assertEqual(by_id["sm_1"], "LIVE")
        self.assertEqual(by_id["sm_2"], "COMPLETED")
        self.assertEqual(by_id["sm_3"], "SCHEDULED")
        self.assertEqual(by_id["sm_4"], "ABANDONED")

        # 2. Entity Sports must fetch chase innings (innings 2+)
        def ent_chase_mock(endpoint: str, params=None):
            if endpoint == "matches/8801/live":
                return {
                    "status": "ok",
                    "response": {"format_str": "ODI", "live_inning_number": 2, "innings": [{"number": 1}, {"number": 2}]},
                }
            if endpoint == "matches/8801/innings/1/commentary":
                return {
                    "status": "ok",
                    "response": {
                        "commentaries": [
                            {"event": "ball", "innings": 1, "over": 0, "ball": 1, "run": 1, "batsman_name": "Batter 1", "bowler_name": "Bowler 1", "commentary": "Pushed to mid-off"}
                        ]
                    },
                }
            if endpoint == "matches/8801/innings/2/commentary":
                return {
                    "status": "ok",
                    "response": {
                        "commentaries": [
                            {"event": "ball", "innings": 2, "over": 3, "ball": 4, "run": 6, "batsman_name": "Chaser", "bowler_name": "Spinner", "commentary": "Launched straight for six"}
                        ]
                    },
                }
            return None

        ent = EntitySportsAdapter(api_token="ENT_KEY", mock_client=ent_chase_mock)
        asyncio.run(ent.connect())
        ent_balls = asyncio.run(ent.fetch_ball_by_ball("ent_8801"))
        self.assertEqual(len(ent_balls), 2)
        self.assertEqual(ent_balls[0].innings, 1)
        self.assertEqual(ent_balls[1].innings, 2)
        self.assertEqual(ent_balls[1].format, "ODI")
        self.assertEqual(ent_balls[1].runs_batter, 6)
        self.assertEqual(ent_balls[1].ball_seq, 2)

        # 3. CricketData must infer format and preserve LHB/bowlingStyle or None instead of hardcoding T20/RHB/Pace
        def cd_mock(endpoint: str, params=None):
            if endpoint == "match_bbb":
                return {
                    "status": "success",
                    "data": {
                        "matchType": "odi",
                        "bbb": [
                            {
                                "inning": 1,
                                "over": 0,
                                "ball": 1,
                                "runs": 4,
                                "batsman": {"name": "Left Batter", "battingStyle": "Left-hand bat"},
                                "bowler": {"name": "Left Spinner", "bowlingStyle": "Slow left-arm orthodox"},
                            },
                            {
                                "inning": 1,
                                "over": 0,
                                "ball": 2,
                                "runs": 0,
                                "batsman": {"name": "Mystery Batter"},
                                "bowler": {"name": "Mystery Bowler"},
                            },
                        ],
                    },
                }
            return None

        cd = CricketDataOrgAdapter(api_key="CD_KEY", mock_client=cd_mock)
        asyncio.run(cd.connect())
        cd_balls = asyncio.run(cd.fetch_ball_by_ball("cric_odi_99"))
        self.assertEqual(len(cd_balls), 2)
        self.assertEqual(cd_balls[0].format, "ODI")
        self.assertEqual(cd_balls[0].batter_hand, "LHB")
        self.assertEqual(cd_balls[0].bowler_type, "Slow left-arm orthodox")
        self.assertIsNone(cd_balls[1].batter_hand)
        self.assertIsNone(cd_balls[1].bowler_type)

    def test_15_cricbuzz_format_innings_and_style_fidelity(self):
        """Verifies RapidApiCricbuzzAdapter uses real format, inningsId, and player styles without hardcoding."""
        def cb_mock(endpoint: str, params=None):
            if endpoint == "mcenter/v1/5501/comm":
                return {
                    "matchHeader": {"matchFormat": "ODI"},
                    "miniscore": {"inningsId": 2, "batTeam": {"teamScore": 120, "teamWkts": 3}},
                    "commentaryList": [
                        {
                            "overNumber": 21.3,
                            "event": "FOUR",
                            "commText": "Slashed hard through extra cover!",
                            "batsmanStriker": {"batName": "Left Opener", "batStyle": "Left-hand bat"},
                            "batsmanNonStriker": {"batName": "Partner"},
                            "bowlerStriker": {"bowlName": "Left Spinner", "bowlStyle": "Slow left-arm orthodox"},
                        },
                        {
                            "overNumber": 21.2,
                            "inningsId": 2,
                            "event": "DOT",
                            "commText": "Defended back cleanly.",
                            "batsmanStriker": {"batName": "Left Opener"},
                            "batsmanNonStriker": {"batName": "Partner"},
                            "bowlerStriker": {"bowlName": "Left Spinner"},
                        },
                    ],
                }
            return None

        cb = RapidApiCricbuzzAdapter(api_key="CB_KEY", mock_client=cb_mock)
        asyncio.run(cb.connect())
        balls = asyncio.run(cb.fetch_ball_by_ball("cricbuzz_5501"))
        self.assertEqual(len(balls), 2)
        # Reversed chronologically -> 21.2 is index 0, 21.3 is index 1
        self.assertEqual(balls[0].format, "ODI")
        self.assertEqual(balls[0].innings, 2)
        self.assertIsNone(balls[0].batter_hand)
        self.assertIsNone(balls[0].bowler_type)
        self.assertEqual(balls[1].format, "ODI")
        self.assertEqual(balls[1].innings, 2)
        self.assertEqual(balls[1].batter_hand, "LHB")
        self.assertEqual(balls[1].bowler_type, "Slow left-arm orthodox")


if __name__ == "__main__":
    unittest.main()
