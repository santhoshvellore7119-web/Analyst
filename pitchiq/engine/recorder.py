"""
PitchIQ Raw Provider Record-and-Replay Layer
Saves raw provider API responses and canonical deliveries with timestamps to JSONL,
and replays recorded feeds deterministically without live network dependency.
"""

import os
import json
import time
import asyncio
from typing import Dict, Any, List, Optional, AsyncGenerator
from pitchiq.data.schema import CanonicalDelivery
from pitchiq.engine.adapters import FeedAdapter

RECORDINGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "recordings")


class FeedRecorder:
    """Appends raw provider events and normalized CanonicalDelivery records to JSONL."""

    def __init__(self, base_dir: str = RECORDINGS_DIR, enabled: Optional[bool] = None):
        self.base_dir = base_dir
        if enabled is None:
            enabled = os.getenv("RECORD_LIVE_FEEDS", "true").lower() in ("1", "true", "yes")
        self.enabled = enabled

    def _file_for_match(self, match_id: str) -> str:
        safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(match_id))
        return os.path.join(self.base_dir, f"{safe_id}.jsonl")

    def record_raw(
        self,
        match_id: str,
        provider_id: str,
        raw_payload: Dict[str, Any],
        source_timestamp: Optional[float] = None,
        delivery: Optional[CanonicalDelivery] = None,
        delay_ms: Optional[float] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Writes a single timestamped event record to disk when recording is active."""
        if not self.enabled:
            return None
        os.makedirs(self.base_dir, exist_ok=True)
        path = self._file_for_match(match_id)
        deliv_dict = None
        if delivery is not None:
            deliv_dict = delivery.model_dump() if hasattr(delivery, "model_dump") else delivery.dict()

        entry = {
            "match_id": match_id,
            "provider_id": provider_id,
            "source_timestamp": source_timestamp or time.time(),
            "arrival_timestamp": time.time(),
            "delay_ms": delay_ms,
            "telemetry": telemetry,
            "raw_payload": raw_payload,
            "canonical_delivery": deliv_dict,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return path

    def load_recording(self, match_id: str) -> List[Dict[str, Any]]:
        """Reads recorded JSONL entries in chronological order."""
        path = self._file_for_match(match_id)
        if not os.path.exists(path):
            return []
        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def verify_reconciliation(self, match_id: str, final_runs: int, final_wickets: int) -> Dict[str, Any]:
        """Reconciles a recorded delivery sequence against an official post-match scorecard."""
        records = self.load_recording(match_id)
        deliveries = [r["canonical_delivery"] for r in records if r.get("canonical_delivery")]
        if not deliveries:
            return {"matched": False, "reason": "No canonical deliveries recorded"}

        last = deliveries[-1]
        sum_runs = sum(int(d.get("total_runs", 0)) for d in deliveries)
        sum_wkts = sum(1 for d in deliveries if d.get("is_wicket"))
        rec_score = int(last.get("current_score", 0)) or sum_runs
        rec_wkts = int(last.get("wickets", 0)) or sum_wkts

        runs_diff = rec_score - final_runs
        wkts_diff = rec_wkts - final_wickets
        return {
            "match_id": match_id,
            "deliveries_recorded": len(deliveries),
            "recorded_score": rec_score,
            "recorded_wickets": rec_wkts,
            "official_score": final_runs,
            "official_wickets": final_wickets,
            "runs_diff": runs_diff,
            "wickets_diff": wkts_diff,
            "matched": (runs_diff == 0 and wkts_diff == 0),
        }


class RecordedFeedReplayAdapter(FeedAdapter):
    """Deterministically replays recorded JSONL provider responses as CanonicalDelivery events."""

    def __init__(self, match_id: str, base_dir: str = RECORDINGS_DIR, speed_multiplier: float = 0.0):
        self.match_id = match_id
        self.recorder = FeedRecorder(base_dir=base_dir, enabled=False)
        self.speed_multiplier = speed_multiplier
        self.records: List[Dict[str, Any]] = []
        self.is_connected = False
        self._running = False

    async def connect(self) -> bool:
        self.records = self.recorder.load_recording(self.match_id)
        self.is_connected = len(self.records) > 0
        self._running = self.is_connected
        return self.is_connected

    async def stream(self) -> AsyncGenerator[CanonicalDelivery, None]:
        delay = 0.0 if self.speed_multiplier <= 0 else (1.5 / self.speed_multiplier)
        for rec in self.records:
            if not self._running:
                break
            d_dict = rec.get("canonical_delivery")
            if d_dict:
                yield CanonicalDelivery(**d_dict)
            if delay > 0:
                await asyncio.sleep(delay)

    async def close(self):
        self._running = False
        self.is_connected = False


feed_recorder = FeedRecorder()
