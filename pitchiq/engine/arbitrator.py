"""
PitchIQ Dual-Provider Cross-Check Arbitrator & Graceful Degradation Ladder
Compares primary and secondary live feeds, deduplicates/reorders events,
holds last agreed state on disagreement, and logs structured discrepancies.
"""

import time
from enum import Enum
from typing import Dict, Any, List, Optional, Set
from pitchiq.data.schema import CanonicalDelivery


class ServiceTier(str, Enum):
    FULL_SERVICE = "FULL_SERVICE"
    NO_VISION = "NO_VISION"
    NO_FIELD = "NO_FIELD"
    SCORECARD_ONLY = "SCORECARD_ONLY"
    FROZEN_STALE = "FROZEN_STALE"


class CrossCheckArbitrator:
    """
    Validates, deduplicates, and cross-checks live delivery streams across
    multiple providers (e.g. CricketData.org vs RapidAPI Cricbuzz).
    """

    def __init__(self, max_discrepancies: int = 200):
        self.seen_event_ids: Set[str] = set()
        self.last_seq_by_match: Dict[str, int] = {}
        self.last_agreed_state: Dict[str, Dict[str, Any]] = {}
        self.secondary_cache: Dict[str, Dict[str, Any]] = {}
        self.discrepancies: List[Dict[str, Any]] = []
        self.corrections_stream: List[Dict[str, Any]] = []
        self.max_discrepancies = max_discrepancies

    @staticmethod
    def _ball_key(d: CanonicalDelivery) -> str:
        return f"{d.match_id}:{d.innings}:{d.over}.{d.ball}"

    def ingest_event(
        self,
        delivery: CanonicalDelivery,
        role: str = "primary",
        require_quorum: bool = False,
    ) -> Dict[str, Any]:
        """
        Ingests a CanonicalDelivery event with idempotency, late/out-of-order detection,
        and optional dual-vendor cross-checking.
        """
        if not delivery or not delivery.match_id:
            return {"accepted": False, "status": "CORRUPT_EVENT", "reason": "Missing delivery or match_id"}

        # Validate basic cricket bounds before acceptance
        if delivery.runs_batter < 0 or delivery.runs_batter > 6 or delivery.wickets < 0 or delivery.wickets > 10:
            self._log_discrepancy(
                match_id=delivery.match_id,
                ball_key=self._ball_key(delivery),
                kind="INVALID_BOUNDS",
                details={"runs_batter": delivery.runs_batter, "wickets": delivery.wickets, "provider": delivery.provider},
            )
            return {"accepted": False, "status": "CORRUPT_BOUNDS", "reason": "Illegal cricket score bounds"}

        # Idempotent deduplication by SHA-256 event_id
        dedup_key = f"{role}:{delivery.event_id}"
        if dedup_key in self.seen_event_ids:
            return {"accepted": False, "status": "DUPLICATE_IGNORED", "event_id": delivery.event_id}
        self.seen_event_ids.add(dedup_key)

        b_key = self._ball_key(delivery)
        last_seq = self.last_seq_by_match.get(delivery.match_id, 0)

        # Late / out-of-order detection
        is_out_of_order = delivery.ball_seq > 0 and delivery.ball_seq < last_seq
        if is_out_of_order:
            correction = {
                "type": "LATE_CORRECTION_EVENT",
                "match_id": delivery.match_id,
                "ball_key": b_key,
                "ball_seq": delivery.ball_seq,
                "expected_min_seq": last_seq,
                "provider": delivery.provider,
                "timestamp": time.time(),
            }
            self.corrections_stream.append(correction)

        if delivery.ball_seq > last_seq:
            self.last_seq_by_match[delivery.match_id] = delivery.ball_seq

        snapshot = {
            "total_runs": delivery.total_runs,
            "current_score": delivery.current_score,
            "wickets": delivery.wickets,
            "is_wicket": delivery.is_wicket,
            "batter": delivery.batter,
            "provider": delivery.provider,
            "timestamp": time.time(),
        }

        if role == "secondary":
            self.secondary_cache[b_key] = snapshot
            return {"accepted": True, "status": "SECONDARY_RECORDED", "ball_key": b_key}

        # Check secondary cache if cross-checking is active
        sec = self.secondary_cache.get(b_key)
        if sec is not None:
            mismatch = (
                sec["total_runs"] != snapshot["total_runs"]
                or sec["is_wicket"] != snapshot["is_wicket"]
                or (snapshot["current_score"] > 0 and sec["current_score"] > 0 and sec["current_score"] != snapshot["current_score"])
            )
            if mismatch:
                self._log_discrepancy(
                    match_id=delivery.match_id,
                    ball_key=b_key,
                    kind="PROVIDER_DISAGREEMENT",
                    details={"primary": snapshot, "secondary": sec},
                )
                if require_quorum:
                    return {
                        "accepted": False,
                        "status": "DISCREPANCY_HELD",
                        "held_state": self.last_agreed_state.get(delivery.match_id),
                        "ball_key": b_key,
                    }

        self.last_agreed_state[delivery.match_id] = snapshot
        return {
            "accepted": True,
            "status": "LATE_ACCEPTED_WITH_CORRECTION" if is_out_of_order else "ACCEPTED",
            "out_of_order": is_out_of_order,
            "ball_key": b_key,
        }

    def _log_discrepancy(self, match_id: str, ball_key: str, kind: str, details: Dict[str, Any]):
        self.discrepancies.append({
            "match_id": match_id,
            "ball_key": ball_key,
            "kind": kind,
            "details": details,
            "timestamp": time.time(),
        })
        if len(self.discrepancies) > self.max_discrepancies:
            self.discrepancies.pop(0)

    def get_discrepancies(self, match_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if match_id:
            return [d for d in self.discrepancies if d["match_id"] == match_id]
        return list(self.discrepancies)

    @staticmethod
    def compute_service_tier(
        has_ball_by_ball: bool,
        has_radar_speed: bool,
        has_live_field: bool,
        last_update_age_s: float,
        stale_threshold_s: float = 30.0,
        connection_status: str = "STREAMING",
    ) -> ServiceTier:
        """Determines the current rung on the Graceful Degradation Ladder."""
        if connection_status in ("DISCONNECTED", "ERROR") or last_update_age_s > stale_threshold_s:
            return ServiceTier.FROZEN_STALE
        if not has_ball_by_ball:
            return ServiceTier.SCORECARD_ONLY
        if not has_radar_speed and not has_live_field:
            return ServiceTier.NO_FIELD
        if not has_radar_speed:
            return ServiceTier.NO_VISION
        return ServiceTier.FULL_SERVICE


cross_check_arbitrator = CrossCheckArbitrator()
