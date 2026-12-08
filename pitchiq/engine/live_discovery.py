"""
PitchIQ Live Match Auto-Discovery & Global Feed Adapter
Separates real LIVE provider discovery from SIMULATED_DEMO fixtures and HISTORICAL_REPLAY.
Never silently returns simulated matches as genuine live matches.
When credentials are not configured in .env, returns an explicit UNCONFIGURED provider status.
"""

import time
import asyncio
from typing import Dict, Any, List, Optional
from pitchiq.data.schema import CanonicalMatch
from pitchiq.engine.adapters import adapter_registry


class LiveMatchScanner:
    """
    Scans and monitors active in-progress matches globally via AdapterRegistry.
    Enforces clean separation between:
    - LIVE: Genuine matches from external API providers (CricketData.org, Cricbuzz, Sportmonks).
    - SIMULATED_DEMO: Segregated static demonstration fixtures for UI preview.
    - HISTORICAL_REPLAY: Historical matches from DuckDB archive.
    """

    def __init__(self):
        self.last_scan_time = 0.0
        self.cached_live_response: Optional[Dict[str, Any]] = None
        self._init_simulated_fixtures()

    def _init_simulated_fixtures(self):
        """Initializes separate demonstration fixtures clearly badged as SIMULATED."""
        self.simulated_fixtures = [
            {
                "match_id": "DEMO_TEST_IND_AUS",
                "provider": "SIMULATED",
                "format": "TEST",
                "team1": "India",
                "team2": "Australia",
                "venue": "Melbourne Cricket Ground, Melbourne",
                "series": "Border-Gavaskar Trophy - 4th Test (Day 3)",
                "status": "IN_PROGRESS",
                "badge": "SIMULATED",
                "is_simulated": True,
                "simulation_notice": "Simulated demonstration fixture for UI and predictive model preview.",
                "innings": 2,
                "current_score": 184,
                "wickets": 3,
                "over": 54,
                "ball": 2,
                "crr": 3.39,
                "target": 320,
                "runs_needed": 136,
                "striker": "V Kohli",
                "non_striker": "RR Pant",
                "bowler": "PJ Cummins",
                "bowler_type": "Right-arm Pace"
            },
            {
                "match_id": "DEMO_T20_CSK_MI",
                "provider": "SIMULATED",
                "format": "T20",
                "team1": "Chennai Super Kings",
                "team2": "Mumbai Indians",
                "venue": "M. A. Chidambaram Stadium, Chepauk",
                "series": "Indian Premier League - Match 34",
                "status": "IN_PROGRESS",
                "badge": "SIMULATED",
                "is_simulated": True,
                "simulation_notice": "Simulated demonstration fixture for UI and predictive model preview.",
                "innings": 2,
                "current_score": 142,
                "wickets": 4,
                "over": 15,
                "ball": 4,
                "crr": 9.06,
                "target": 188,
                "runs_needed": 46,
                "rrr": 10.62,
                "striker": "MS Dhoni",
                "non_striker": "RA Jadeja",
                "bowler": "JJ Bumrah",
                "bowler_type": "Right-arm Pace"
            },
            {
                "match_id": "DEMO_ODI_ENG_SA",
                "provider": "SIMULATED",
                "format": "ODI",
                "team1": "England",
                "team2": "South Africa",
                "venue": "Lord's, London",
                "series": "ODI International Series - 2nd ODI",
                "status": "IN_PROGRESS",
                "badge": "SIMULATED",
                "is_simulated": True,
                "simulation_notice": "Simulated demonstration fixture for UI and predictive model preview.",
                "innings": 1,
                "current_score": 218,
                "wickets": 5,
                "over": 38,
                "ball": 5,
                "crr": 5.61,
                "target": 0,
                "runs_needed": 0,
                "rrr": 0.0,
                "striker": "JC Buttler",
                "non_striker": "LS Livingstone",
                "bowler": "K Rabada",
                "bowler_type": "Right-arm Pace"
            },
            {
                "match_id": "DEMO_T20_BBL_SIX_SCO",
                "provider": "SIMULATED",
                "format": "T20",
                "team1": "Sydney Sixers",
                "team2": "Perth Scorchers",
                "venue": "Sydney Cricket Ground, Sydney",
                "series": "Big Bash League - Final",
                "status": "IN_PROGRESS",
                "badge": "SIMULATED",
                "is_simulated": True,
                "simulation_notice": "Simulated demonstration fixture for UI and predictive model preview.",
                "innings": 1,
                "current_score": 86,
                "wickets": 2,
                "over": 9,
                "ball": 3,
                "crr": 9.05,
                "target": 0,
                "runs_needed": 0,
                "rrr": 0.0,
                "striker": "JR Philippe",
                "non_striker": "JM Vince",
                "bowler": "AJ Tye",
                "bowler_type": "Right-arm Pace"
            }
        ]

    async def discover_live_matches_async(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Discovers genuine active in-progress matches from live cricket API providers.
        Returns explicit UNCONFIGURED status when credentials are not configured in .env.
        Never silently returns simulated or replay matches as live.
        """
        now = time.time()
        if not force_refresh and self.cached_live_response and (now - self.last_scan_time) < 15.0:
            return self.cached_live_response

        # Check if any live provider credentials are set
        if not adapter_registry.has_configured_live_provider():
            res = {
                "status": "UNCONFIGURED",
                "message": "No live cricket provider credentials configured in .env. Set CRICAPI_KEY or RAPIDAPI_KEY to discover genuine live matches.",
                "active_count": 0,
                "matches": []
            }
            self.cached_live_response = res
            self.last_scan_time = now
            return res

        raw_matches: List[CanonicalMatch] = await adapter_registry.discover_all_live_matches()
        results: List[Dict[str, Any]] = []

        for m in raw_matches:
            results.append({
                "match_id": m.match_id,
                "provider": m.provider,
                "provider_match_id": m.provider_match_id,
                "format": m.format,
                "team1": m.team1,
                "team2": m.team2,
                "venue": m.venue,
                "series": m.series_name or m.competition,
                "status": "LIVE",
                "badge": "LIVE",
                "is_simulated": False,
                "date": m.date,
                "match_status": m.match_status
            })

        if not results:
            res = {
                "status": "NO_LIVE_MATCHES",
                "message": "Live API connected successfully. No live in-progress matches currently active on provider schedule.",
                "active_count": 0,
                "matches": []
            }
        else:
            res = {
                "status": "SUCCESS",
                "active_count": len(results),
                "matches": results
            }

        self.last_scan_time = now
        self.cached_live_response = res
        return res

    def get_simulated_demo_fixtures(self) -> List[Dict[str, Any]]:
        """Returns separate demonstration fixtures explicitly marked as SIMULATED."""
        return self.simulated_fixtures

    async def get_historical_replay_matches_async(self) -> List[Dict[str, Any]]:
        """Returns genuine historical matches from DuckDB store for Replay mode."""
        matches = await adapter_registry.get_replay_matches()
        return [
            {
                "match_id": m.match_id,
                "provider": "REPLAY",
                "provider_match_id": m.provider_match_id,
                "format": m.format,
                "team1": m.team1,
                "team2": m.team2,
                "venue": m.venue,
                "series": m.series_name or m.competition,
                "status": "REPLAY_AVAILABLE",
                "badge": "REPLAY",
                "is_simulated": True,
                "date": m.date
            }
            for m in matches
        ]

    def scan_active_matches(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Synchronous wrapper querying genuine live matches."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(asyncio.run, self.discover_live_matches_async(force_refresh=force_refresh))
                    res = future.result(timeout=10.0)
                    return res.get("matches", [])
            else:
                res = loop.run_until_complete(self.discover_live_matches_async(force_refresh=force_refresh))
                return res.get("matches", [])
        except Exception:
            return []

    def get_match_by_id(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Looks up match across discovered live matches or demo fixtures."""
        # 1. Check cached live matches
        if self.cached_live_response and "matches" in self.cached_live_response:
            for m in self.cached_live_response["matches"]:
                if m["match_id"] == match_id:
                    return m

        # 2. Check simulated demo fixtures
        for df in self.simulated_fixtures:
            if df["match_id"] == match_id:
                return df

        return None


live_scanner = LiveMatchScanner()
