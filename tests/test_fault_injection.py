"""
PitchIQ Chaos, Fault-Injection & Resilience Test Suite (WP1 & WP2)
Verifies raw feed recording/deterministic replay, scorecard reconciliation,
idempotent deduplication, late out-of-order corrections, dual-provider disagreement,
corrupt payload rejection, and graceful degradation ladder.
"""

import os
import tempfile
import unittest
import asyncio

from pitchiq.data.schema import CanonicalDelivery
from pitchiq.engine.recorder import FeedRecorder, RecordedFeedReplayAdapter
from pitchiq.engine.arbitrator import CrossCheckArbitrator, ServiceTier


def _make_delivery(**overrides) -> CanonicalDelivery:
    base = {
        "match_id": "rec_test_01",
        "provider": "CRICDATA",
        "format": "T20",
        "innings": 1,
        "over": 0,
        "ball": 1,
        "ball_seq": 1,
        "batter": "V Kohli",
        "bowler": "JJ Bumrah",
        "runs_batter": 1,
        "runs_extras": 0,
        "total_runs": 1,
        "current_score": 1,
        "wickets": 0,
    }
    base.update(overrides)
    return CanonicalDelivery(**base)


class TestFaultInjectionAndResilience(unittest.TestCase):

    def test_01_record_replay_and_reconciliation(self):
        """Tests recording raw events to JSONL, replaying identically, and scorecard reconciliation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = FeedRecorder(base_dir=tmpdir, enabled=True)
            d1 = _make_delivery(ball=1, ball_seq=1, runs_batter=4, total_runs=4, current_score=4)
            d2 = _make_delivery(ball=2, ball_seq=2, runs_batter=0, total_runs=0, is_wicket=True, wicket_kind="bowled", current_score=4, wickets=1)

            rec.record_raw("rec_test_01", "CRICDATA", {"raw": 1}, delivery=d1)
            rec.record_raw("rec_test_01", "CRICDATA", {"raw": 2}, delivery=d2)

            adapter = RecordedFeedReplayAdapter(match_id="rec_test_01", base_dir=tmpdir, speed_multiplier=0.0)
            self.assertTrue(asyncio.run(adapter.connect()))

            async def drain():
                out = []
                async for ev in adapter.stream():
                    out.append(ev)
                return out

            replayed = asyncio.run(drain())
            self.assertEqual(len(replayed), 2)
            self.assertEqual(replayed[0].event_id, d1.event_id)
            self.assertEqual(replayed[1].is_wicket, True)

            ok_check = rec.verify_reconciliation("rec_test_01", final_runs=4, final_wickets=1)
            self.assertTrue(ok_check["matched"])

            bad_check = rec.verify_reconciliation("rec_test_01", final_runs=10, final_wickets=1)
            self.assertFalse(bad_check["matched"])
            self.assertEqual(bad_check["runs_diff"], -6)

    def test_02_duplicate_out_of_order_and_corrupt_events(self):
        """Tests idempotent deduplication, out-of-order corrections, and bounds rejection."""
        arb = CrossCheckArbitrator()

        d10 = _make_delivery(ball=4, ball_seq=10, current_score=18)
        r1 = arb.ingest_event(d10, role="primary")
        self.assertTrue(r1["accepted"])
        self.assertEqual(r1["status"], "ACCEPTED")

        # Exact duplicate event_id ignored idempotently
        r_dup = arb.ingest_event(d10, role="primary")
        self.assertFalse(r_dup["accepted"])
        self.assertEqual(r_dup["status"], "DUPLICATE_IGNORED")

        # Out-of-order late arrival (ball_seq 8 < 10)
        d8 = _make_delivery(ball=2, ball_seq=8, current_score=14)
        r_late = arb.ingest_event(d8, role="primary")
        self.assertTrue(r_late["accepted"])
        self.assertTrue(r_late["out_of_order"])
        self.assertEqual(len(arb.corrections_stream), 1)

        # Corrupt bounds (bypass Pydantic using model_construct to test arbitrator defense)
        d_bad = CanonicalDelivery.model_construct(
            match_id="rec_test_01", provider="CRICDATA", format="T20",
            innings=1, over=0, ball=5, ball_seq=11, batter="V Kohli", bowler="JJ Bumrah",
            runs_batter=9, runs_extras=0, total_runs=9, current_score=27, wickets=0,
            is_wicket=False, event_id="bad_evt_1",
        )
        r_bad = arb.ingest_event(d_bad, role="primary")
        self.assertFalse(r_bad["accepted"])
        self.assertEqual(r_bad["status"], "CORRUPT_BOUNDS")

    def test_03_dual_provider_disagreement_holds_agreed_state(self):
        """Tests cross-checking holds last agreed state when primary and secondary disagree."""
        arb = CrossCheckArbitrator()

        p1 = _make_delivery(provider="CRICDATA", ball=1, ball_seq=1, total_runs=1, current_score=10)
        s1 = _make_delivery(provider="CRICBUZZ", ball=1, ball_seq=1, total_runs=1, current_score=10)
        self.assertTrue(arb.ingest_event(s1, role="secondary")["accepted"])
        self.assertTrue(arb.ingest_event(p1, role="primary", require_quorum=True)["accepted"])

        # Ball 2: Providers disagree (6 vs 4)
        s2 = _make_delivery(provider="CRICBUZZ", ball=2, ball_seq=2, runs_batter=4, total_runs=4, current_score=14)
        p2 = _make_delivery(provider="CRICDATA", ball=2, ball_seq=2, runs_batter=6, total_runs=6, current_score=16)
        arb.ingest_event(s2, role="secondary")
        res = arb.ingest_event(p2, role="primary", require_quorum=True)

        self.assertFalse(res["accepted"])
        self.assertEqual(res["status"], "DISCREPANCY_HELD")
        self.assertEqual(res["held_state"]["current_score"], 10)
        self.assertEqual(len(arb.get_discrepancies("rec_test_01")), 1)

    def test_04_degradation_ladder_and_staleness(self):
        """Tests all 5 rungs of the Graceful Degradation Ladder including stale feeds."""
        self.assertEqual(
            CrossCheckArbitrator.compute_service_tier(True, True, True, 2.0, 30.0, "STREAMING"),
            ServiceTier.FULL_SERVICE,
        )
        self.assertEqual(
            CrossCheckArbitrator.compute_service_tier(True, False, True, 2.0, 30.0, "STREAMING"),
            ServiceTier.NO_VISION,
        )
        self.assertEqual(
            CrossCheckArbitrator.compute_service_tier(True, False, False, 2.0, 30.0, "STREAMING"),
            ServiceTier.NO_FIELD,
        )
        self.assertEqual(
            CrossCheckArbitrator.compute_service_tier(False, False, False, 2.0, 30.0, "STREAMING"),
            ServiceTier.SCORECARD_ONLY,
        )
        self.assertEqual(
            CrossCheckArbitrator.compute_service_tier(True, True, True, 45.0, 30.0, "STREAMING"),
            ServiceTier.FROZEN_STALE,
        )


if __name__ == "__main__":
    unittest.main()
