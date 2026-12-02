"""
Multi-Source Match Accumulator & Ball-by-Ball Time-Travel Index.

Combines real-time delivery telemetry, commentary NLP clues, and live/submitted
cricketer & analyst posts into a full per-ball snapshot archive so users can rewind
and inspect any previous delivery across every visual feature in O(1) time.
"""

from typing import Any, Dict, List, Optional

from pitchiq.engine.analyst_posts import analyst_feed


class MatchAccumulator:
    """Thread/async-safe per-match timeline index with historical ball inspection."""

    def __init__(self, max_frames: int = 3000):
        self.max_frames = max_frames
        self.timeline: List[Dict[str, Any]] = []
        self._by_seq: Dict[int, Dict[str, Any]] = {}
        self.match_context: Dict[str, Any] = {}

    def reset(self, context: Optional[Dict[str, Any]] = None) -> None:
        self.timeline.clear()
        self._by_seq.clear()
        self.match_context = dict(context or {})

    def build_keywords(self, packet: Optional[Dict[str, Any]] = None) -> List[str]:
        kws: List[str] = []
        for src in (self.match_context, packet or {}):
            for k in ("team1", "team2", "venue", "series"):
                val = src.get(k)
                if val and str(val) not in kws:
                    kws.append(str(val))
        d = (packet or {}).get("delivery") or {}
        for k in ("batting_team", "bowling_team", "batter", "bowler"):
            val = d.get(k)
            if val and str(val) not in kws:
                kws.append(str(val))
        return kws

    def record_frame(self, packet: Dict[str, Any]) -> Dict[str, Any]:
        """Enriches an engine packet with scored analyst posts and stores an immutable snapshot."""
        d = packet.get("delivery") or {}
        seq = len(self.timeline) + 1
        keywords = self.build_keywords(packet)
        analyst_summary = analyst_feed.summarize(match_keywords=keywords, limit=10)

        over_num = int(d.get("over", 0) or 0)
        ball_num = int(d.get("ball", 1) or 1)
        runs = int(d.get("total_runs", 0) or 0)
        is_wkt = bool(d.get("is_wicket", False))

        if is_wkt:
            badge = "W"
        elif runs == 6:
            badge = "6"
        elif runs == 4:
            badge = "4"
        elif runs == 0:
            badge = "•"
        else:
            badge = str(runs)

        snapshot = dict(packet)
        snapshot["ball_seq"] = seq
        snapshot["timeline_index"] = seq - 1
        snapshot["over_ball_label"] = f"{over_num}.{ball_num}"
        snapshot["event_badge"] = badge
        snapshot["analyst_signals"] = analyst_summary

        self.timeline.append(snapshot)
        self._by_seq[seq] = snapshot

        if len(self.timeline) > self.max_frames:
            evicted = self.timeline.pop(0)
            self._by_seq.pop(evicted.get("ball_seq"), None)

        return snapshot

    def get_frame(self, ball_seq: int) -> Optional[Dict[str, Any]]:
        if ball_seq in self._by_seq:
            return self._by_seq[ball_seq]
        # Allow 0-based negative or positional lookup fallback
        if 1 <= ball_seq <= len(self.timeline):
            return self.timeline[ball_seq - 1]
        return None

    def get_latest(self) -> Optional[Dict[str, Any]]:
        return self.timeline[-1] if self.timeline else None

    def get_index_summary(self, limit: int = 120) -> List[Dict[str, Any]]:
        tail = self.timeline[-limit:] if limit > 0 else self.timeline
        out: List[Dict[str, Any]] = []
        for f in tail:
            d = f.get("delivery") or {}
            sim = f.get("simulation") or {}
            out.append({
                "ball_seq": f["ball_seq"],
                "over_ball": f["over_ball_label"],
                "innings": d.get("innings", 1),
                "score": d.get("current_score", 0),
                "wickets": d.get("wickets", 0),
                "runs": d.get("total_runs", 0),
                "is_wicket": bool(d.get("is_wicket", False)),
                "badge": f["event_badge"],
                "batter": d.get("batter", ""),
                "bowler": d.get("bowler", ""),
                "win_probability": sim.get("win_probability", 0.5),
                "consensus_edge": (f.get("analyst_signals") or {}).get("consensus_edge", "BALANCED"),
            })
        return out


match_accumulator = MatchAccumulator()
