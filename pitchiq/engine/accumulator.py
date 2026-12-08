"""
Multi-Source Match Accumulator & Ball-by-Ball Time-Travel Index.

Maintains strict source-isolated timelines (e.g., REPLAY vs MANUAL vs LIVE) so
background replays never mix into manual commentary or live feeds. Stores complete
per-ball snapshots indexed by `ball_seq` for O(1) historical ball rewind.
"""

from typing import Any, Dict, List, Optional

from pitchiq.engine.analyst_posts import analyst_feed


class MatchAccumulator:
    """Async-safe, source-isolated per-match timeline index with historical ball inspection."""

    def __init__(self, max_frames: int = 3000):
        self.max_frames = max_frames
        self.active_mode: str = "REPLAY"
        self.timelines_by_mode: Dict[str, List[Dict[str, Any]]] = {}
        self._seq_maps_by_mode: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self.match_context: Dict[str, Any] = {}

    @property
    def timeline(self) -> List[Dict[str, Any]]:
        return self.timelines_by_mode.setdefault(self.active_mode, [])

    @property
    def _by_seq(self) -> Dict[int, Dict[str, Any]]:
        return self._seq_maps_by_mode.setdefault(self.active_mode, {})

    def reset(self, context: Optional[Dict[str, Any]] = None, clear_all: bool = False) -> None:
        ctx = dict(context or {})
        mode = str(ctx.get("adapter_type") or self.active_mode or "REPLAY").upper()
        self.active_mode = mode
        if clear_all:
            self.timelines_by_mode.clear()
            self._seq_maps_by_mode.clear()
        else:
            self.timelines_by_mode[mode] = []
            self._seq_maps_by_mode[mode] = {}
        self.match_context = ctx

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
        """Enriches an engine packet with scored analyst posts and stores it in its source-isolated timeline."""
        mode = str(packet.get("adapter_type") or self.active_mode or "REPLAY").upper()
        self.active_mode = mode
        tl = self.timelines_by_mode.setdefault(mode, [])
        seq_map = self._seq_maps_by_mode.setdefault(mode, {})

        d = packet.get("delivery") or {}
        seq = len(tl) + 1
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
        snapshot["timeline_mode"] = mode
        snapshot["ball_seq"] = seq
        snapshot["timeline_index"] = seq - 1
        snapshot["over_ball_label"] = f"{over_num}.{ball_num}"
        snapshot["event_badge"] = badge
        snapshot["analyst_signals"] = analyst_summary

        tl.append(snapshot)
        seq_map[seq] = snapshot

        if len(tl) > self.max_frames:
            evicted = tl.pop(0)
            seq_map.pop(evicted.get("ball_seq"), None)

        return snapshot

    def get_frame(self, ball_seq: int, mode: Optional[str] = None) -> Optional[Dict[str, Any]]:
        target_mode = str(mode or self.active_mode).upper()
        seq_map = self._seq_maps_by_mode.get(target_mode, {})
        tl = self.timelines_by_mode.get(target_mode, [])
        if ball_seq in seq_map:
            return seq_map[ball_seq]
        if 1 <= ball_seq <= len(tl):
            return tl[ball_seq - 1]
        return None

    def get_latest(self, mode: Optional[str] = None) -> Optional[Dict[str, Any]]:
        target_mode = str(mode or self.active_mode).upper()
        tl = self.timelines_by_mode.get(target_mode, [])
        return tl[-1] if tl else None

    def replace_mode_frames(self, mode: str, packets: List[Dict[str, Any]]) -> None:
        """Rebuilds the timeline for a given mode (used after scorer undo/edit corrections)."""
        target_mode = str(mode or "MANUAL").upper()
        self.timelines_by_mode[target_mode] = []
        self._seq_maps_by_mode[target_mode] = {}
        prev_mode = self.active_mode
        for pkt in packets:
            pkt_copy = dict(pkt)
            pkt_copy["adapter_type"] = target_mode
            self.record_frame(pkt_copy)
        self.active_mode = target_mode if packets else prev_mode

    def get_index_summary(self, limit: int = 120, mode: Optional[str] = None) -> List[Dict[str, Any]]:
        target_mode = str(mode or self.active_mode).upper()
        tl = self.timelines_by_mode.get(target_mode, [])
        tail = tl[-limit:] if limit > 0 else tl
        out: List[Dict[str, Any]] = []
        for f in tail:
            d = f.get("delivery") or {}
            sim = f.get("simulation") or {}
            out.append({
                "ball_seq": f["ball_seq"],
                "timeline_mode": f.get("timeline_mode", target_mode),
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
