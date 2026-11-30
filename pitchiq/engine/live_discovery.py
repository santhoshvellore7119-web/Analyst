"""
PitchIQ Live Match Auto-Discovery & Global Feed Adapter
Automatically searches for and discovers in-progress cricket matches worldwide across
Test, ODI, and T20 formats directly via the pluggable AdapterRegistry.
Never invents synthetic scores, ball counts, or fake bowling speeds.
When external API keys are not configured, cleanly exposes historical replay fixtures
from the DuckDB archive with explicit REPLAY provenance badges.
"""

import time
import asyncio
from typing import Dict, Any, List, Optional
from pitchiq.data.schema import CanonicalMatch
from pitchiq.engine.adapters import adapter_registry


class LiveMatchScanner:
    """
    Scans and monitors active in-progress matches globally via AdapterRegistry.
    Surfaces genuine match metadata and honest provenance badges (LIVE / REPLAY).
    """

    def __init__(self):
        self.last_scan_time = 0.0
        self.cached_matches: List[Dict[str, Any]] = []

    async def scan_active_matches_async(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Asynchronously discovers active matches from all registered live providers."""
        now = time.time()
        if not force_refresh and self.cached_matches and (now - self.last_scan_time) < 15.0:
            return self.cached_matches

        raw_matches: List[CanonicalMatch] = await adapter_registry.discover_all_live_matches()
        results: List[Dict[str, Any]] = []

        for m in raw_matches:
            is_live_provider = m.provider in ["CRICDATA", "CRICBUZZ", "SPORTMONKS"]
            badge = "LIVE" if is_live_provider else "REPLAY"
            results.append({
                "match_id": m.match_id,
                "provider": m.provider,
                "provider_match_id": m.provider_match_id,
                "format": m.format,
                "team1": m.team1,
                "team2": m.team2,
                "venue": m.venue,
                "series": m.series_name or m.competition,
                "status": "LIVE" if is_live_provider else "REPLAY_AVAILABLE",
                "badge": badge,
                "is_simulated": not is_live_provider,
                "date": m.date,
                "match_status": m.match_status
            })

        self.last_scan_time = now
        self.cached_matches = results
        return results

    def scan_active_matches(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Synchronous wrapper for scan_active_matches_async."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Running inside an active event loop: create future or return cached
                if self.cached_matches and not force_refresh:
                    return self.cached_matches
                # Run coroutine in a separate worker thread to avoid blocking loop
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(asyncio.run, self.scan_active_matches_async(force_refresh=force_refresh))
                    return future.result(timeout=10.0)
            else:
                return loop.run_until_complete(self.scan_active_matches_async(force_refresh=force_refresh))
        except Exception as e:
            # Fallback to replay adapter directly from DuckDB
            try:
                replay_ad = adapter_registry.get_adapter("REPLAY")
                if replay_ad:
                    matches = asyncio.run(replay_ad.discover_live_matches())
                    return [
                        {
                            "match_id": m.match_id,
                            "provider": "REPLAY",
                            "provider_match_id": m.provider_match_id,
                            "format": m.format,
                            "team1": m.team1,
                            "team2": m.team2,
                            "venue": m.venue,
                            "series": m.series_name,
                            "status": "REPLAY_AVAILABLE",
                            "badge": "REPLAY",
                            "is_simulated": True,
                            "date": m.date
                        }
                        for m in matches
                    ]
            except Exception:
                pass
            return self.cached_matches

    def get_match_by_id(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Returns specific active match by id."""
        for m in self.cached_matches:
            if m["match_id"] == match_id:
                return m
        # Scan if not found
        matches = self.scan_active_matches(force_refresh=True)
        for m in matches:
            if m["match_id"] == match_id:
                return m
        return None


live_scanner = LiveMatchScanner()
