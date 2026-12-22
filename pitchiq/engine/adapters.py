"""
PitchIQ Feed Adapter Architecture
Provides pluggable real-time cricket data adapters:
1. BaseProviderAdapter: Standard contract for all cricket feeds.
2. CricketDataOrgAdapter: Real-world CricAPI / CricketData.org REST API client.
3. SportmonksAdapter: Sportmonks live cricket API client.
4. RapidApiCricbuzzAdapter: RapidAPI Cricbuzz live matches and commentary client.
5. ReplayAdapter: High-fidelity historical ball-by-ball streaming with speed multiplier.
6. ManualScorerAdapter: Interactive real-time scorer allowing users to score in-progress live matches.
7. HttpPollAdapter: Configurable template for external REST score APIs with custom field mappings.
8. AdapterRegistry: Central provider registration and discovery engine.
"""

from abc import ABC, abstractmethod
import asyncio
import time
import json
import os
import re
import defusedxml.ElementTree as ET
import urllib.request
import urllib.parse
import urllib.error
import duckdb
from typing import AsyncGenerator, Dict, Any, Optional, List, Set, Callable

from pitchiq.data.schema import (
    CanonicalDelivery,
    CanonicalMatch,
    CanonicalMatchInfo,
    CanonicalInnings,
    MatchFormat,
    MatchStatus
)
from pitchiq.engine.state_engine import MatchStateManager

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")


class FeedAdapter(ABC):
    """Abstract base class for all PitchIQ live data adapters."""

    def __init__(self, name: str):
        self.name = name
        self.is_connected = False
        self.is_simulated = False
        self.badge = "SIMULATED"

    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection or initialize data source."""
        pass

    @abstractmethod
    async def stream(self) -> AsyncGenerator[CanonicalDelivery, None]:
        """Yields validated CanonicalDelivery events in real time."""
        pass

    @abstractmethod
    async def close(self):
        """Release resources or terminate connection."""
        pass


class BaseProviderAdapter(FeedAdapter):
    """
    Unified contract for live cricket data providers.
    Supports match discovery, deep match details, and ball-by-ball telemetry.
    """

    def __init__(self, provider_id: str, name: str, is_simulated: bool = False, badge: str = "LIVE"):
        super().__init__(name=name)
        self.provider_id = provider_id
        self.is_simulated = is_simulated
        self.badge = badge
        self.last_error: Optional[str] = None
        self.last_sync_time: float = 0.0
        self._match_telemetry: Dict[str, Dict[str, Any]] = {}

    def _update_match_telemetry(
        self,
        match_id: str,
        deliveries_count: Optional[int] = None,
        expected_balls: Optional[int] = None,
        delay_ms: Optional[float] = None,
        delivered_runs: Optional[int] = None,
        delivered_wickets: Optional[int] = None,
        scorecard_runs: Optional[int] = None,
        scorecard_wickets: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Logs per-match delivery coverage fraction, p95 delay, and scorecard mismatches."""
        rec = self._match_telemetry.setdefault(
            match_id,
            {
                "match_id": match_id,
                "provider_id": self.provider_id,
                "balls_delivered": 0,
                "expected_balls": 0,
                "fraction_balls_delivered": 0.0,
                "delay_samples_ms": [],
                "delay_p95_ms": 0.0,
                "scorecard_runs": None,
                "scorecard_wickets": None,
                "scorecard_mismatches": 0,
            },
        )
        if deliveries_count is not None:
            rec["balls_delivered"] = max(rec["balls_delivered"], int(deliveries_count))
        if expected_balls is not None and expected_balls > 0:
            rec["expected_balls"] = max(rec["expected_balls"], int(expected_balls))
        if rec["expected_balls"] > 0:
            rec["fraction_balls_delivered"] = round(min(1.0, rec["balls_delivered"] / rec["expected_balls"]), 4)
        elif rec["balls_delivered"] > 0:
            rec["fraction_balls_delivered"] = 1.0

        if delay_ms is not None:
            samples = rec["delay_samples_ms"]
            samples.append(round(float(delay_ms), 2))
            if len(samples) > 200:
                samples.pop(0)
            sorted_s = sorted(samples)
            p95_idx = min(len(sorted_s) - 1, int(0.95 * (len(sorted_s) - 1)))
            rec["delay_p95_ms"] = sorted_s[p95_idx]

        if scorecard_runs is not None:
            rec["scorecard_runs"] = int(scorecard_runs)
        if scorecard_wickets is not None:
            rec["scorecard_wickets"] = int(scorecard_wickets)

        if (
            delivered_runs is not None
            and rec["scorecard_runs"] is not None
            and (delivered_runs != rec["scorecard_runs"] or (delivered_wickets is not None and rec["scorecard_wickets"] is not None and delivered_wickets != rec["scorecard_wickets"]))
        ):
            rec["scorecard_mismatches"] += 1
        return rec

    def get_match_telemetry(self) -> Dict[str, Dict[str, Any]]:
        return self._match_telemetry

    def _finalize_ball_fetch(
        self,
        match_id: str,
        all_deliveries: List[CanonicalDelivery],
        new_deliveries: List[CanonicalDelivery],
        raw_payload: Any,
        delay_ms: float,
        scorecard_runs: Optional[int] = None,
        scorecard_wickets: Optional[int] = None,
        expected_balls: Optional[int] = None,
    ) -> List[CanonicalDelivery]:
        """Updates per-match provider telemetry and records raw payloads to JSONL."""
        from pitchiq.engine.recorder import feed_recorder

        delivered_runs = sum(d.total_runs for d in all_deliveries) if all_deliveries else 0
        delivered_wickets = sum(1 for d in all_deliveries if d.is_wicket) if all_deliveries else 0
        legal_count = sum(1 for d in all_deliveries if d.is_legal)
        if expected_balls is None and all_deliveries:
            by_inn: Dict[int, int] = {}
            for d in all_deliveries:
                pos = d.over * 6 + d.ball
                if pos > by_inn.get(d.innings, 0):
                    by_inn[d.innings] = pos
            expected_balls = max(legal_count, sum(by_inn.values()))

        telemetry = self._update_match_telemetry(
            match_id=match_id,
            deliveries_count=legal_count if legal_count > 0 else len(all_deliveries),
            expected_balls=expected_balls,
            delay_ms=delay_ms,
            delivered_runs=delivered_runs if all_deliveries else None,
            delivered_wickets=delivered_wickets if all_deliveries else None,
            scorecard_runs=scorecard_runs,
            scorecard_wickets=scorecard_wickets,
        )
        if new_deliveries:
            for d in new_deliveries:
                feed_recorder.record_raw(
                    match_id=match_id,
                    provider_id=self.provider_id,
                    raw_payload=raw_payload if d is new_deliveries[-1] else {"event_id": d.event_id, "ball_seq": d.ball_seq},
                    delivery=d,
                    delay_ms=delay_ms,
                    telemetry={
                        "fraction_balls_delivered": telemetry["fraction_balls_delivered"],
                        "delay_p95_ms": telemetry["delay_p95_ms"],
                        "scorecard_mismatches": telemetry["scorecard_mismatches"],
                    },
                )
        elif raw_payload is not None:
            feed_recorder.record_raw(
                match_id=match_id,
                provider_id=self.provider_id,
                raw_payload=raw_payload,
                delay_ms=delay_ms,
                telemetry={
                    "fraction_balls_delivered": telemetry["fraction_balls_delivered"],
                    "delay_p95_ms": telemetry["delay_p95_ms"],
                    "scorecard_mismatches": telemetry["scorecard_mismatches"],
                },
            )
        return new_deliveries

    async def discover_live_matches(self) -> List[CanonicalMatch]:
        """Discovers currently active live matches from the provider."""
        return []

    async def fetch_match_details(self, match_id: str) -> Optional[CanonicalMatch]:
        """Fetches detailed match setup, teams, and active score for match_id."""
        return None

    async def fetch_scorecard(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Fetches structured scorecard for match_id."""
        return None

    async def fetch_ball_by_ball(self, match_id: str, since_seq: int = 0) -> List[CanonicalDelivery]:
        """Fetches new deliveries occurred after sequence since_seq."""
        return []


_SM_FINISHED_STATUSES = {"FINISHED", "FT", "COMPLETED"}
_SM_ABANDONED_STATUSES = {"ABAN.", "ABANDONED", "CANCL.", "CANCELLED", "NO RESULT", "NR"}
_SM_SCHEDULED_STATUSES = {"NS", "UPCOMING", "SCHEDULED", "POSTP.", "POSTPONED", "DELAYED"}


def _normalize_cricket_format(raw_fmt: Any) -> str:
    """Normalize provider format strings into T20, ODI, or TEST."""
    val = str(raw_fmt or "T20").upper()
    if "ODI" in val or "LIST A" in val:
        return "ODI"
    if "TEST" in val or "FIRST" in val or "4-DAY" in val:
        return "TEST"
    return "T20"


def _normalize_batter_hand(raw_style: Any) -> Optional[str]:
    """Parse LHB/RHB batting hand from provider metadata, or None when unprovided."""
    if not raw_style:
        return None
    val = str(raw_style).strip().lower()
    if "lhb" in val or "left" in val:
        return "LHB"
    if "rhb" in val or "right" in val:
        return "RHB"
    return None


def _normalize_bowler_type(raw_style: Any) -> Optional[str]:
    """Preserve provider bowling style cleanly, or None when omitted."""
    if not raw_style:
        return None
    val = str(raw_style).strip()
    return val or None


def _normalize_sportmonks_status(raw_status: Any) -> str:
    """Map Sportmonks fixture status to LIVE, SCHEDULED, COMPLETED, or ABANDONED."""
    val = str(raw_status or "").strip().upper()
    if not val or val in _SM_SCHEDULED_STATUSES:
        return "SCHEDULED"
    if val in _SM_ABANDONED_STATUSES:
        return "ABANDONED"
    if val in _SM_FINISHED_STATUSES:
        return "COMPLETED"
    return "LIVE"


class CricketDataOrgAdapter(BaseProviderAdapter):
    """
    Live API client for CricketData.org (formerly CricAPI).
    Fetches real-time international and domestic matches with live scorecards and commentary.
    When ball-by-ball commentary (bbbEnabled: true) is available on the provider tier,
    it parses authentic delivery-by-delivery telemetry into CanonicalDelivery events.
    When only scorecards are exposed, it updates scorecard state honestly without
    generating synthetic balls.
    """

    def __init__(self, api_key: Optional[str] = None, mock_client: Optional[Any] = None):
        super().__init__(provider_id="CRICDATA", name="CricketData.org Live API", is_simulated=False, badge="LIVE")
        self.api_key = api_key or os.getenv("CRICAPI_KEY", "")
        self.base_url = "https://api.cricapi.com/v1"
        self.mock_client = mock_client
        self._running = False
        self.active_match_id: Optional[str] = None
        self._match_formats: Dict[str, str] = {}

    async def connect(self) -> bool:
        if not self.api_key and not self.mock_client:
            self.last_error = "CRICAPI_KEY environment variable not configured"
            self.is_connected = False
            return False
        self.is_connected = True
        self._running = True
        return True

    def _http_get(self, endpoint: str, params: Dict[str, str]) -> Optional[Dict[str, Any]]:
        """Synchronous HTTP GET with timeout, error handling, or mock interception."""
        if self.mock_client:
            return self.mock_client(endpoint, params)

        if not self.api_key:
            return None
        params["apikey"] = self.api_key
        query_string = urllib.parse.urlencode(params)
        url = f"{self.base_url}/{endpoint}?{query_string}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PitchIQ-CricketPlatform/2.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                if data.get("status") == "success":
                    self.last_sync_time = time.time()
                    return data
                else:
                    self.last_error = data.get("reason", "API returned non-success status")
                    return None
        except Exception as e:
            self.last_error = str(e)
            return None

    async def discover_live_matches(self) -> List[CanonicalMatch]:
        """Queries current live matches across global cricket leagues."""
        if not self.is_connected and not self.mock_client and not self.api_key:
            return []
        
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, "currentMatches", {"offset": "0"})
        if not data or "data" not in data:
            return []

        matches: List[CanonicalMatch] = []
        for m in data.get("data", []):
            try:
                # Infer format
                match_type = str(m.get("matchType", "t20")).upper()
                fmt = "T20"
                if "ODI" in match_type:
                    fmt = "ODI"
                elif "TEST" in match_type:
                    fmt = "TEST"

                team_info = m.get("teamInfo", [])
                t1 = team_info[0].get("name", "Team 1") if len(team_info) > 0 else m.get("teams", ["Team 1", "Team 2"])[0]
                t2 = team_info[1].get("name", "Team 2") if len(team_info) > 1 else m.get("teams", ["Team 1", "Team 2"])[1]

                raw_id = str(m.get("id"))
                norm_mid = f"cric_{raw_id}"
                self._match_formats[norm_mid] = fmt
                self._match_formats[raw_id] = fmt
                match = CanonicalMatch(
                    match_id=norm_mid,
                    provider="CRICDATA",
                    provider_match_id=raw_id,
                    format=fmt,
                    competition=m.get("name", "Cricket Match"),
                    series_name=m.get("series_name", m.get("name")),
                    venue=m.get("venue", "International Stadium"),
                    team1=t1,
                    team2=t2,
                    date=m.get("date", time.strftime("%Y-%m-%d")),
                    match_status="LIVE" if m.get("matchStarted") and not m.get("matchEnded") else "COMPLETED"
                )
                matches.append(match)
            except Exception as e:
                self.last_error = f"Parse match error: {e}"
                continue

        return matches

    async def fetch_match_details(self, match_id: str) -> Optional[CanonicalMatch]:
        """Fetches detailed match setup, teams, and active scorecard status."""
        raw_id = match_id.replace("cric_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, "match_info", {"id": raw_id})
        if not data or "data" not in data:
            return None
        m = data["data"]
        match_type = str(m.get("matchType", "t20")).upper()
        fmt = "T20"
        if "ODI" in match_type:
            fmt = "ODI"
        elif "TEST" in match_type:
            fmt = "TEST"
        team_info = m.get("teamInfo", [])
        t1 = team_info[0].get("name", "Team 1") if len(team_info) > 0 else m.get("teams", ["Team 1", "Team 2"])[0]
        t2 = team_info[1].get("name", "Team 2") if len(team_info) > 1 else m.get("teams", ["Team 1", "Team 2"])[1]
        return CanonicalMatch(
            match_id=f"cric_{m.get('id')}",
            provider="CRICDATA",
            provider_match_id=str(m.get("id")),
            format=fmt,
            competition=m.get("name", "Cricket Match"),
            series_name=m.get("series_name", m.get("name")),
            venue=m.get("venue", "Unknown Venue"),
            team1=t1,
            team2=t2,
            date=m.get("date", time.strftime("%Y-%m-%d")),
            match_status="LIVE" if m.get("matchStarted") and not m.get("matchEnded") else "COMPLETED"
        )

    async def fetch_scorecard(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Fetches live scorecard breakdown from CricketData.org match_scorecard endpoint."""
        raw_id = match_id.replace("cric_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, "match_scorecard", {"id": raw_id})
        if not data or "data" not in data:
            # Fallback to match_info for score summary
            info_data = await loop.run_in_executor(None, self._http_get, "match_info", {"id": raw_id})
            if info_data and "data" in info_data:
                return info_data["data"]
            return None
        return data["data"]

    async def fetch_ball_by_ball(self, match_id: str, since_seq: int = 0) -> List[CanonicalDelivery]:
        """
        Fetches ball-by-ball delivery telemetry from CricketData.org match_bbb endpoint.
        Returns verified CanonicalDelivery list with SHA-256 deduplication event_id.
        If bbbEnabled is false on the provider tier, returns empty list without inventing events.
        """
        norm_id = match_id if match_id.startswith("cric_") else f"cric_{match_id}"
        raw_id = match_id.replace("cric_", "")
        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()
        data = await loop.run_in_executor(None, self._http_get, "match_bbb", {"id": raw_id})
        delay_ms = (time.perf_counter() - t0) * 1000.0
        if not data or "data" not in data:
            return []

        bbb_data = data["data"]
        deliveries_list = list(bbb_data.get("bbb") or bbb_data.get("ballByBall") or bbb_data.get("deliveries") or [])
        if not deliveries_list:
            self._finalize_ball_fetch(norm_id, [], [], data, delay_ms)
            return []

        def _delivery_sort_key(item: Dict[str, Any]):
            return (
                int(item.get("inning", 1) or 1),
                int(item.get("over", 0) or 0),
                int(item.get("ball", 1) or 1),
            )

        if len(deliveries_list) > 1 and _delivery_sort_key(deliveries_list[0]) > _delivery_sort_key(deliveries_list[-1]):
            deliveries_list.reverse()
        deliveries_list.sort(key=_delivery_sort_key)

        sc_runs = bbb_data.get("totalRuns") or (bbb_data.get("score")[0].get("r") if isinstance(bbb_data.get("score"), list) and bbb_data.get("score") else None)
        sc_wkts = bbb_data.get("totalWickets") or (bbb_data.get("score")[0].get("w") if isinstance(bbb_data.get("score"), list) and bbb_data.get("score") else None)

        raw_match_type = bbb_data.get("matchType") or bbb_data.get("format") or data.get("matchType")
        if raw_match_type:
            match_format = _normalize_cricket_format(raw_match_type)
            self._match_formats[norm_id] = match_format
        else:
            match_format = self._match_formats.get(norm_id) or self._match_formats.get(raw_id) or "T20"

        all_deliveries: List[CanonicalDelivery] = []
        new_deliveries: List[CanonicalDelivery] = []
        for idx, item in enumerate(deliveries_list):
            ball_seq = idx + 1
            batsman_info = item.get("batsman") or {}
            batter_name = batsman_info.get("name", "Striker") if isinstance(batsman_info, dict) else str(batsman_info)
            bowler_info = item.get("bowler") or {}
            bowler_name = bowler_info.get("name", "Bowler") if isinstance(bowler_info, dict) else str(bowler_info)
            non_striker_info = item.get("nonStriker") or {}
            non_striker_name = non_striker_info.get("name", "Non-Striker") if isinstance(non_striker_info, dict) else str(non_striker_info)

            raw_batter_style = (
                (batsman_info.get("battingStyle") or batsman_info.get("batter_hand"))
                if isinstance(batsman_info, dict)
                else None
            ) or item.get("battingStyle") or item.get("batter_hand")
            raw_bowler_style = (
                (bowler_info.get("bowlingStyle") or bowler_info.get("bowler_type"))
                if isinstance(bowler_info, dict)
                else None
            ) or item.get("bowlingStyle") or item.get("bowler_type")
            batter_hand = _normalize_batter_hand(raw_batter_style)
            bowler_type = _normalize_bowler_type(raw_bowler_style)

            runs_batter = int(item.get("runs", 0))
            extra_runs = int(item.get("extras", 0))
            extra_type = str(item.get("extraType") or "").lower()
            is_wicket = bool(item.get("isWicket", False))
            dismissal_kind = str(item.get("dismissal") or "")
            dismissed_player = str(item.get("dismissedPlayer") or (batter_name if is_wicket else ""))
            raw_speed = item.get("speed")
            speed_kmh = float(raw_speed) if raw_speed is not None else None

            is_wide = "wide" in extra_type
            is_noball = "noball" in extra_type or "no-ball" in extra_type
            is_legal = not (is_wide or is_noball)

            delivery = CanonicalDelivery(
                match_id=norm_id,
                provider="CRICDATA",
                format=match_format,
                innings=int(item.get("inning", 1)),
                over=int(item.get("over", 0)),
                ball=int(item.get("ball", 1)),
                ball_seq=ball_seq,
                is_legal=is_legal,
                batter=batter_name,
                bowler=bowler_name,
                non_striker=non_striker_name,
                batter_hand=batter_hand,
                bowler_type=bowler_type,
                runs_batter=runs_batter,
                runs_extras=extra_runs,
                total_runs=runs_batter + extra_runs,
                extra_type=extra_type,
                is_wicket=is_wicket,
                wicket_kind=dismissal_kind,
                dismissed_player=dismissed_player,
                speed_kmh=speed_kmh,
                timestamp=time.time()
            )
            all_deliveries.append(delivery)
            if ball_seq > since_seq:
                new_deliveries.append(delivery)

        return self._finalize_ball_fetch(
            norm_id, all_deliveries, new_deliveries, data, delay_ms,
            scorecard_runs=int(sc_runs) if sc_runs is not None else None,
            scorecard_wickets=int(sc_wkts) if sc_wkts is not None else None,
        )

    async def stream(self, match_id: Optional[str] = None) -> AsyncGenerator[CanonicalDelivery, None]:
        """Streams authentic deliveries sequentially as they occur in live match."""
        target_id = match_id or self.active_match_id
        if not target_id:
            live_matches = await self.discover_live_matches()
            if live_matches:
                target_id = live_matches[0].match_id
                self.active_match_id = target_id
            else:
                self.last_error = "No active live matches discovered on CricketData.org feed."
                return

        seen_event_ids: Set[str] = set()
        last_seq = 0
        while self.is_connected and self._running:
            try:
                new_deliveries = await self.fetch_ball_by_ball(target_id, since_seq=last_seq)
                for d in new_deliveries:
                    if d.event_id not in seen_event_ids:
                        seen_event_ids.add(d.event_id)
                        last_seq = max(last_seq, d.ball_seq)
                        yield d
            except Exception as e:
                self.last_error = f"Stream polling exception: {e}"
            await asyncio.sleep(4.0)

    async def close(self):
        self._running = False
        self.is_connected = False


class SportmonksAdapter(BaseProviderAdapter):
    """
    Client for Sportmonks Cricket API.
    Provides verified official live ball-by-ball and scorecard feeds.
    """

    def __init__(self, api_token: Optional[str] = None, mock_client: Optional[Any] = None):
        super().__init__(provider_id="SPORTMONKS", name="Sportmonks Cricket API", is_simulated=False, badge="LIVE")
        self.api_token = api_token or os.getenv("SPORTMONKS_TOKEN", "")
        self.base_url = "https://cricket.sportmonks.com/api/v2.0"
        self.mock_client = mock_client
        self._running = False
        self.active_match_id: Optional[str] = None
        self._match_formats: Dict[str, str] = {}

    async def connect(self) -> bool:
        if not self.api_token and not self.mock_client:
            self.last_error = "SPORTMONKS_TOKEN environment variable not configured"
            self.is_connected = False
            return False
        self.is_connected = True
        self._running = True
        return True

    def _http_get(self, endpoint: str, params: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
        if self.mock_client:
            return self.mock_client(endpoint, params)
        if not self.api_token:
            return None
        p = params.copy() if params else {}
        p["api_token"] = self.api_token
        query = urllib.parse.urlencode(p)
        url = f"{self.base_url}/{endpoint}?{query}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PitchIQ-CricketPlatform/2.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                self.last_sync_time = time.time()
                return data
        except Exception as e:
            self.last_error = str(e)
            return None

    async def discover_live_matches(self) -> List[CanonicalMatch]:
        if not self.is_connected and not self.mock_client and not self.api_token:
            return []
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, "livescores", {"include": "localteam,visitorteam,venue"})
        if not data or "data" not in data:
            return []
        matches: List[CanonicalMatch] = []
        for m in data.get("data", []):
            try:
                t1 = m.get("localteam", {}).get("name", "Team 1")
                t2 = m.get("visitorteam", {}).get("name", "Team 2")
                v = m.get("venue", {}).get("name", "International Stadium")
                mid = str(m.get("id"))
                raw_fmt = str(m.get("type", "T20")).upper()
                fmt = "ODI" if "ODI" in raw_fmt else ("TEST" if "TEST" in raw_fmt else "T20")
                matches.append(CanonicalMatch(
                    match_id=f"sm_{mid}",
                    provider="SPORTMONKS",
                    provider_match_id=mid,
                    format=fmt,
                    competition=str(m.get("round") or "Sportmonks Live Match"),
                    venue=v,
                    team1=t1,
                    team2=t2,
                    date=str(m.get("starting_at", ""))[:10] or time.strftime("%Y-%m-%d"),
                    match_status=_normalize_sportmonks_status(m.get("status")),
                ))
            except Exception:
                continue
        return matches

    async def fetch_match_details(self, match_id: str) -> Optional[CanonicalMatch]:
        """Fetches fixture metadata from Sportmonks fixtures/{id} endpoint."""
        raw_id = match_id.replace("sm_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(
            None, self._http_get, f"fixtures/{raw_id}", {"include": "localteam,visitorteam,venue,scoreboards"}
        )
        if not data or "data" not in data or not isinstance(data["data"], dict):
            return None
        m = data["data"]
        t1 = (m.get("localteam") or {}).get("name", "Team 1")
        t2 = (m.get("visitorteam") or {}).get("name", "Team 2")
        v = (m.get("venue") or {}).get("name", "International Stadium")
        raw_fmt = str(m.get("type", "T20")).upper()
        fmt = "ODI" if "ODI" in raw_fmt else ("TEST" if "TEST" in raw_fmt else "T20")
        return CanonicalMatch(
            match_id=f"sm_{raw_id}",
            provider="SPORTMONKS",
            provider_match_id=raw_id,
            format=fmt,
            competition=str(m.get("round") or "Sportmonks Match"),
            venue=v,
            team1=t1,
            team2=t2,
            date=str(m.get("starting_at", ""))[:10] or time.strftime("%Y-%m-%d"),
            match_status=_normalize_sportmonks_status(m.get("status")),
        )

    async def fetch_scorecard(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Fetches scoreboards and batting lineup from Sportmonks fixtures/{id}."""
        raw_id = match_id.replace("sm_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(
            None, self._http_get, f"fixtures/{raw_id}", {"include": "scoreboards,batting,bowling,lineup"}
        )
        if not data or "data" not in data:
            return None
        return data["data"]

    async def fetch_ball_by_ball(self, match_id: str, since_seq: int = 0) -> List[CanonicalDelivery]:
        """Fetches and normalizes ball-by-ball events from Sportmonks fixtures/{id}?include=balls."""
        norm_id = match_id if match_id.startswith("sm_") else f"sm_{match_id}"
        raw_id = match_id.replace("sm_", "")
        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()
        data = await loop.run_in_executor(
            None, self._http_get, f"fixtures/{raw_id}", {"include": "balls,scoreboards"}
        )
        delay_ms = (time.perf_counter() - t0) * 1000.0
        if not data or "data" not in data:
            return []

        fixture = data["data"] if isinstance(data["data"], dict) else {}
        balls_raw = fixture.get("balls") or []
        if isinstance(balls_raw, dict) and "data" in balls_raw:
            balls_raw = balls_raw["data"]
        if not balls_raw:
            self._finalize_ball_fetch(norm_id, [], [], data, delay_ms)
            return []

        scoreboards = fixture.get("scoreboards") or []
        if isinstance(scoreboards, dict) and "data" in scoreboards:
            scoreboards = scoreboards["data"]
        sc_runs = None
        sc_wkts = None
        if isinstance(scoreboards, list) and scoreboards:
            active_sb = scoreboards[-1]
            sc_runs = active_sb.get("total")
            sc_wkts = active_sb.get("wickets")

        raw_fmt = str(fixture.get("type", "T20")).upper()
        fmt = "ODI" if "ODI" in raw_fmt else ("TEST" if "TEST" in raw_fmt else "T20")

        all_deliveries: List[CanonicalDelivery] = []
        new_deliveries: List[CanonicalDelivery] = []
        for idx, item in enumerate(balls_raw):
            ball_seq = idx + 1
            ball_code = item.get("ball", 0.1)
            if isinstance(ball_code, dict):
                over_val = int(ball_code.get("over", 0))
                ball_val = max(1, int(ball_code.get("ball", 1)))
            else:
                bf = float(ball_code)
                over_val = int(bf)
                ball_val = max(1, int(round((bf - over_val) * 10)))

            sb_tag = str(item.get("scoreboard") or "S1")
            innings_num = 2 if sb_tag.endswith("2") else (3 if sb_tag.endswith("3") else (4 if sb_tag.endswith("4") else 1))

            score_obj = item.get("score") or {}
            runs_val = int(score_obj.get("runs", 0)) if isinstance(score_obj, dict) else 0
            is_noball = bool(score_obj.get("noball", False)) if isinstance(score_obj, dict) else False
            is_bye = bool(score_obj.get("bye", False)) if isinstance(score_obj, dict) else False
            is_leg_bye = bool(score_obj.get("leg_bye", False)) if isinstance(score_obj, dict) else False
            score_name = str(score_obj.get("name", "")).lower() if isinstance(score_obj, dict) else ""
            is_wide = bool(score_obj.get("wide", False)) or "wide" in score_name
            is_wicket = bool(score_obj.get("is_wicket", False) or score_obj.get("out", False)) if isinstance(score_obj, dict) else False

            extra_type = ""
            runs_batter = runs_val
            runs_extras = 0
            if is_wide:
                extra_type = "wide"
                runs_batter = 0
                runs_extras = max(1, runs_val)
            elif is_noball:
                extra_type = "noball"
                runs_extras = 1
                runs_batter = max(0, runs_val - 1)
            elif is_leg_bye:
                extra_type = "legbye"
                runs_batter = 0
                runs_extras = runs_val
            elif is_bye:
                extra_type = "bye"
                runs_batter = 0
                runs_extras = runs_val

            bat = item.get("batsman") or {}
            bwl = item.get("bowler") or {}
            ns = item.get("non_striker") or {}
            batter_name = bat.get("fullname") or bat.get("name") or "Striker" if isinstance(bat, dict) else str(bat)
            bowler_name = bwl.get("fullname") or bwl.get("name") or "Bowler" if isinstance(bwl, dict) else str(bwl)
            non_striker_name = ns.get("fullname") or ns.get("name") or "Non-Striker" if isinstance(ns, dict) else str(ns)
            raw_speed = item.get("speed")

            delivery = CanonicalDelivery(
                match_id=norm_id,
                provider="SPORTMONKS",
                format=fmt,
                innings=innings_num,
                over=over_val,
                ball=ball_val,
                ball_seq=ball_seq,
                is_legal=not (is_wide or is_noball),
                batter=batter_name,
                bowler=bowler_name,
                non_striker=non_striker_name,
                batter_hand="RHB",
                bowler_type="Right-arm Pace",
                runs_batter=runs_batter,
                runs_extras=runs_extras,
                total_runs=runs_batter + runs_extras,
                extra_type=extra_type,
                is_wicket=is_wicket,
                wicket_kind=str(item.get("dismissal") or ("caught" if is_wicket else "")),
                dismissed_player=batter_name if is_wicket else "",
                speed_kmh=float(raw_speed) if raw_speed is not None else None,
                timestamp=time.time(),
            )
            all_deliveries.append(delivery)
            if ball_seq > since_seq:
                new_deliveries.append(delivery)

        return self._finalize_ball_fetch(
            norm_id,
            all_deliveries,
            new_deliveries,
            data,
            delay_ms,
            scorecard_runs=int(sc_runs) if sc_runs is not None else None,
            scorecard_wickets=int(sc_wkts) if sc_wkts is not None else None,
        )

    async def stream(self, match_id: Optional[str] = None) -> AsyncGenerator[CanonicalDelivery, None]:
        target_id = match_id or self.active_match_id
        if not target_id:
            matches = await self.discover_live_matches()
            if matches:
                target_id = matches[0].match_id
                self.active_match_id = target_id
            else:
                self.last_error = "No active live matches discovered on Sportmonks feed."
                return

        seen_event_ids: Set[str] = set()
        last_seq = 0
        while self.is_connected and self._running:
            try:
                new_deliveries = await self.fetch_ball_by_ball(target_id, since_seq=last_seq)
                for d in new_deliveries:
                    if d.event_id not in seen_event_ids:
                        seen_event_ids.add(d.event_id)
                        last_seq = max(last_seq, d.ball_seq)
                        yield d
            except Exception as e:
                self.last_error = f"Sportmonks stream polling exception: {e}"
            await asyncio.sleep(4.0)

    async def close(self):
        self._running = False
        self.is_connected = False


class RapidApiCricbuzzAdapter(BaseProviderAdapter):
    """
    RapidAPI Cricbuzz Cricket live score client.
    Fetches active international matches, domestic leagues, and ball commentary.
    Converts Cricbuzz commentary lines into CanonicalDelivery events with deduplication.
    """

    def __init__(self, api_key: Optional[str] = None, host: Optional[str] = None, mock_client: Optional[Any] = None):
        super().__init__(provider_id="CRICBUZZ", name="Cricbuzz Live Feed", is_simulated=False, badge="LIVE")
        self.api_key = api_key or os.getenv("RAPIDAPI_KEY", "")
        self.host = host or os.getenv("RAPIDAPI_HOST", "cricbuzz-cricket.p.rapidapi.com")
        self.mock_client = mock_client
        self._running = False
        self.active_match_id: Optional[str] = None
        self._match_formats: Dict[str, str] = {}

    async def connect(self) -> bool:
        if not self.api_key and not self.mock_client:
            self.last_error = "RAPIDAPI_KEY environment variable not configured"
            self.is_connected = False
            return False
        self.is_connected = True
        self._running = True
        return True

    def _http_get(self, endpoint: str, params: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
        if self.mock_client:
            return self.mock_client(endpoint, params)
        if not self.api_key:
            return None
        query_string = urllib.parse.urlencode(params) if params else ""
        url = f"https://{self.host}/{endpoint}"
        if query_string:
            url += f"?{query_string}"
        try:
            headers = {
                "X-RapidAPI-Key": self.api_key,
                "X-RapidAPI-Host": self.host,
                "User-Agent": "PitchIQ-CricketPlatform/2.0"
            }
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                self.last_sync_time = time.time()
                return data
        except Exception as e:
            self.last_error = str(e)
            return None

    async def discover_live_matches(self) -> List[CanonicalMatch]:
        """Discovers live in-progress cricket matches from Cricbuzz."""
        if not self.is_connected and not self.mock_client and not self.api_key:
            return []
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, "matches/v1/live", None)
        if not data or "typeMatches" not in data:
            return []

        matches: List[CanonicalMatch] = []
        for tm in data.get("typeMatches", []):
            for sm in tm.get("seriesMatches", []):
                ad_wrap = sm.get("seriesAdWrapper") or sm
                for m in ad_wrap.get("matches", []):
                    minfo = m.get("matchInfo", {})
                    if not minfo:
                        continue
                    mid = str(minfo.get("matchId", ""))
                    t1 = minfo.get("team1", {}).get("teamName", "Team 1")
                    t2 = minfo.get("team2", {}).get("teamName", "Team 2")
                    vinfo = minfo.get("venueInfo", {})
                    venue = f"{vinfo.get('ground', '')}, {vinfo.get('city', '')}".strip(", ") or "International Stadium"
                    fmt = _normalize_cricket_format(minfo.get("matchFormat", "T20"))
                    norm_mid = f"cricbuzz_{mid}"
                    self._match_formats[norm_mid] = fmt
                    self._match_formats[mid] = fmt

                    matches.append(CanonicalMatch(
                        match_id=norm_mid,
                        provider="CRICBUZZ",
                        provider_match_id=mid,
                        format=fmt,
                        competition=minfo.get("seriesName", "Cricket Series"),
                        series_name=minfo.get("seriesName", ""),
                        venue=venue,
                        team1=t1,
                        team2=t2,
                        date=time.strftime("%Y-%m-%d"),
                        match_status="LIVE"
                    ))
        return matches

    async def fetch_match_details(self, match_id: str) -> Optional[CanonicalMatch]:
        """Fetches match details for a specific match_id from Cricbuzz."""
        matches = await self.discover_live_matches()
        for m in matches:
            if m.match_id == match_id or m.provider_match_id == match_id.replace("cricbuzz_", ""):
                return m
        raw_id = match_id.replace("cricbuzz_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, f"mcenter/v1/{raw_id}/comm", None)
        if data and "matchHeader" in data:
            mh = data["matchHeader"]
            return CanonicalMatch(
                match_id=f"cricbuzz_{raw_id}",
                provider="CRICBUZZ",
                provider_match_id=raw_id,
                format=str(mh.get("matchFormat", "T20")).upper(),
                competition=str(mh.get("matchDescription", "Cricket Match")),
                venue="International Stadium",
                team1="Team 1",
                team2="Team 2",
                date=time.strftime("%Y-%m-%d"),
                match_status="LIVE"
            )
        return None

    async def fetch_scorecard(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Fetches scorecard overview from Cricbuzz."""
        raw_id = match_id.replace("cricbuzz_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, f"mcenter/v1/{raw_id}/scard", None)
        if not data:
            data = await loop.run_in_executor(None, self._http_get, f"mcenter/v1/{raw_id}/comm", None)
            if data and "matchHeader" in data:
                return data["matchHeader"]
            return None
        return data

    async def fetch_ball_by_ball(self, match_id: str, since_seq: int = 0) -> List[CanonicalDelivery]:
        """
        Fetches ball commentary from Cricbuzz mcenter commentary endpoint
        and parses into CanonicalDelivery instances.
        """
        norm_id = match_id if match_id.startswith("cricbuzz_") else f"cricbuzz_{match_id}"
        raw_id = match_id.replace("cricbuzz_", "")
        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()
        data = await loop.run_in_executor(None, self._http_get, f"mcenter/v1/{raw_id}/comm", None)
        delay_ms = (time.perf_counter() - t0) * 1000.0
        if not data or "commentaryList" not in data:
            return []

        comm_list = data.get("commentaryList", [])
        # Commentary is provided in reverse-chronological order, reverse to process sequentially
        chrono_comm = list(reversed(comm_list))
        all_deliveries: List[CanonicalDelivery] = []
        new_deliveries: List[CanonicalDelivery] = []

        miniscore = data.get("miniscore") or {}
        match_hdr = data.get("matchHeader") or {}
        score_details = miniscore.get("matchScoreDetails") or {}
        raw_hdr_fmt = match_hdr.get("matchFormat") or score_details.get("matchFormat") or data.get("matchFormat")
        if raw_hdr_fmt:
            match_format = _normalize_cricket_format(raw_hdr_fmt)
            self._match_formats[norm_id] = match_format
        else:
            match_format = self._match_formats.get(norm_id) or self._match_formats.get(raw_id) or "T20"

        default_innings = int(miniscore.get("inningsId") or len(score_details.get("inningsScoreList") or []) or 1)
        default_innings = max(1, min(4, default_innings))

        bat_team = miniscore.get("batTeam") or {}
        sc_runs = bat_team.get("teamScore")
        sc_wkts = bat_team.get("teamWkts")

        for idx, item in enumerate(chrono_comm):
            ball_seq = idx + 1

            over_num_float = float(item.get("overNumber", 0.0))
            over_val = int(over_num_float)
            ball_val = int(round((over_num_float - over_val) * 10))
            if ball_val == 0:
                ball_val = 1

            comm_text = str(item.get("commText", ""))
            event_code = str(item.get("event", "")).upper()

            # Parse outcomes
            runs_batter = 0
            extra_runs = 0
            extra_type = ""
            is_wicket = False
            wicket_kind = ""

            if event_code == "SIX":
                runs_batter = 6
            elif event_code == "FOUR":
                runs_batter = 4
            elif event_code in ["1", "2", "3", "4", "5", "6"]:
                runs_batter = int(event_code)
            elif "WIDE" in event_code or "wide" in comm_text.lower():
                extra_runs = 1
                extra_type = "wide"
            elif "NO BALL" in event_code or "noball" in comm_text.lower() or "no ball" in comm_text.lower():
                extra_runs = 1
                extra_type = "noball"
            elif "WICKET" in event_code or item.get("wicket"):
                is_wicket = True
                w_info = item.get("wicket") or {}
                wicket_kind = str(w_info.get("wktType", "caught"))
            elif event_code == "DOT":
                runs_batter = 0

            is_wide = "wide" in extra_type
            is_noball = "noball" in extra_type
            is_legal = not (is_wide or is_noball)

            striker_info = item.get("batsmanStriker") or {}
            striker_name = striker_info.get("batName", "Striker") if isinstance(striker_info, dict) else str(striker_info)
            non_striker_info = item.get("batsmanNonStriker") or {}
            non_striker_name = non_striker_info.get("batName", "Non-Striker") if isinstance(non_striker_info, dict) else str(non_striker_info)
            bowler_info = item.get("bowlerStriker") or {}
            bowler_name = bowler_info.get("bowlName", "Bowler") if isinstance(bowler_info, dict) else str(bowler_info)

            raw_bhand = (
                (striker_info.get("batStyle") or striker_info.get("battingStyle") or striker_info.get("batter_hand"))
                if isinstance(striker_info, dict)
                else None
            ) or item.get("batter_hand")
            raw_btype = (
                (bowler_info.get("bowlStyle") or bowler_info.get("bowlingStyle") or bowler_info.get("bowler_type"))
                if isinstance(bowler_info, dict)
                else None
            ) or item.get("bowler_type")
            item_innings = int(item.get("inningsId") or item.get("innings") or default_innings)
            item_innings = max(1, min(4, item_innings))

            from pitchiq.engine.commentary_parser import commentary_parser
            intel = commentary_parser.parse(comm_text)

            delivery = CanonicalDelivery(
                match_id=norm_id,
                provider="CRICBUZZ",
                format=match_format,
                innings=item_innings,
                over=over_val,
                ball=ball_val,
                ball_seq=ball_seq,
                is_legal=is_legal,
                batter=striker_name,
                bowler=bowler_name,
                non_striker=non_striker_name,
                batter_hand=_normalize_batter_hand(raw_bhand),
                bowler_type=_normalize_bowler_type(raw_btype),
                runs_batter=runs_batter,
                runs_extras=extra_runs,
                total_runs=runs_batter + extra_runs,
                extra_type=extra_type,
                is_wicket=is_wicket,
                wicket_kind=wicket_kind or (intel.get("dismissal_kind") or ""),
                dismissed_player=striker_name if is_wicket else "",
                fielders_involved=[intel["fielder_involved"]] if intel.get("fielder_involved") else [],
                shot_type=intel.get("shot_type"),
                shot_zone=intel.get("shot_zone"),
                pitch_line=intel.get("pitch_line"),
                pitch_length=intel.get("pitch_length"),
                commentary=comm_text or None,
                speed_kmh=None, # Cricbuzz commentary does not include radar speed; label null honestly
                timestamp=time.time()
            )
            all_deliveries.append(delivery)
            if ball_seq > since_seq:
                new_deliveries.append(delivery)

        return self._finalize_ball_fetch(
            norm_id,
            all_deliveries,
            new_deliveries,
            data,
            delay_ms,
            scorecard_runs=int(sc_runs) if sc_runs is not None else None,
            scorecard_wickets=int(sc_wkts) if sc_wkts is not None else None,
        )

    async def stream(self, match_id: Optional[str] = None) -> AsyncGenerator[CanonicalDelivery, None]:
        target_id = match_id or self.active_match_id
        if not target_id:
            matches = await self.discover_live_matches()
            if matches:
                target_id = matches[0].match_id
                self.active_match_id = target_id
            else:
                self.last_error = "No active live matches discovered on Cricbuzz feed."
                return

        seen_event_ids: Set[str] = set()
        last_seq = 0
        while self.is_connected and self._running:
            try:
                new_deliveries = await self.fetch_ball_by_ball(target_id, since_seq=last_seq)
                for d in new_deliveries:
                    if d.event_id not in seen_event_ids:
                        seen_event_ids.add(d.event_id)
                        last_seq = max(last_seq, d.ball_seq)
                        yield d
            except Exception as e:
                self.last_error = f"Stream polling exception: {e}"
            await asyncio.sleep(4.0)

    async def close(self):
        self._running = False
        self.is_connected = False


class EntitySportsAdapter(BaseProviderAdapter):
    """
    Entity Sports Cricket REST API V2 adapter (supports free developer trial tokens).
    Discovers live matches and ingests ball-by-ball commentary parsed via commentary_parser.
    """

    def __init__(self, api_token: Optional[str] = None, mock_client: Optional[Any] = None):
        super().__init__(provider_id="ENTITY_SPORTS", name="Entity Sports Cricket API", is_simulated=False, badge="LIVE")
        self.api_token = api_token or os.getenv("ENTITY_SPORTS_TOKEN", "")
        self.base_url = "https://rest.entitysport.com/v2"
        self.mock_client = mock_client
        self._running = False
        self.active_match_id: Optional[str] = None
        self._match_formats: Dict[str, str] = {}

    async def connect(self) -> bool:
        if not self.api_token and not self.mock_client:
            self.last_error = "ENTITY_SPORTS_TOKEN environment variable not configured"
            self.is_connected = False
            return False
        self.is_connected = True
        self._running = True
        return True

    def _http_get(self, endpoint: str, params: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
        if self.mock_client:
            return self.mock_client(endpoint, params)
        if not self.api_token:
            return None
        p = params.copy() if params else {}
        p["token"] = self.api_token
        query = urllib.parse.urlencode(p)
        url = f"{self.base_url}/{endpoint}?{query}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PitchIQ-CricketPlatform/2.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                if data.get("status") == "ok":
                    self.last_sync_time = time.time()
                    return data
                self.last_error = str(data.get("response", "Entity Sports non-ok status"))
                return None
        except Exception as e:
            self.last_error = str(e)
            return None

    async def discover_live_matches(self) -> List[CanonicalMatch]:
        if not self.is_connected and not self.mock_client and not self.api_token:
            return []
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, "matches", {"status": "3", "per_page": "30"})
        items = ((data or {}).get("response") or {}).get("items", []) if isinstance((data or {}).get("response"), dict) else []
        matches: List[CanonicalMatch] = []
        for m in items:
            try:
                mid = str(m.get("match_id"))
                fmt = _normalize_cricket_format(m.get("format_str", "T20"))
                norm_mid = f"ent_{mid}"
                self._match_formats[norm_mid] = fmt
                self._match_formats[mid] = fmt
                matches.append(CanonicalMatch(
                    match_id=norm_mid,
                    provider="ENTITY_SPORTS",
                    provider_match_id=mid,
                    format=fmt,
                    competition=str((m.get("competition") or {}).get("title") or "Entity Sports Match"),
                    venue=str((m.get("venue") or {}).get("name") or "International Stadium"),
                    team1=str((m.get("teama") or {}).get("name") or "Team 1"),
                    team2=str((m.get("teamb") or {}).get("name") or "Team 2"),
                    date=str(m.get("date_start", ""))[:10] or time.strftime("%Y-%m-%d"),
                    match_status="LIVE",
                ))
            except Exception:
                continue
        return matches

    async def fetch_match_details(self, match_id: str) -> Optional[CanonicalMatch]:
        raw_id = match_id.replace("ent_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, f"matches/{raw_id}/info", None)
        m = (data or {}).get("response") if isinstance(data, dict) else None
        if not isinstance(m, dict):
            return None
        raw_fmt = str(m.get("format_str", "T20")).upper()
        fmt = "ODI" if "ODI" in raw_fmt else ("TEST" if "TEST" in raw_fmt else "T20")
        return CanonicalMatch(
            match_id=f"ent_{raw_id}",
            provider="ENTITY_SPORTS",
            provider_match_id=raw_id,
            format=fmt,
            competition=str((m.get("competition") or {}).get("title") or "Entity Sports Match"),
            venue=str((m.get("venue") or {}).get("name") or "International Stadium"),
            team1=str((m.get("teama") or {}).get("name") or "Team 1"),
            team2=str((m.get("teamb") or {}).get("name") or "Team 2"),
            date=str(m.get("date_start", ""))[:10] or time.strftime("%Y-%m-%d"),
            match_status="LIVE",
        )

    async def fetch_scorecard(self, match_id: str) -> Optional[Dict[str, Any]]:
        raw_id = match_id.replace("ent_", "")
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, self._http_get, f"matches/{raw_id}/live", None)
        return (data or {}).get("response") if isinstance(data, dict) else None

    async def fetch_ball_by_ball(self, match_id: str, since_seq: int = 0) -> List[CanonicalDelivery]:
        norm_id = match_id if match_id.startswith("ent_") else f"ent_{match_id}"
        raw_id = match_id.replace("ent_", "")
        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()

        live_data = await loop.run_in_executor(None, self._http_get, f"matches/{raw_id}/live", None)
        live_resp = (live_data or {}).get("response") if isinstance(live_data, dict) else {}
        if not isinstance(live_resp, dict):
            live_resp = {}

        if live_resp.get("format_str"):
            match_format = _normalize_cricket_format(live_resp.get("format_str"))
            self._match_formats[norm_id] = match_format
        else:
            match_format = self._match_formats.get(norm_id) or self._match_formats.get(raw_id) or "T20"

        innings_numbers: List[int] = []
        raw_innings = live_resp.get("innings") or []
        if isinstance(raw_innings, list):
            for inn in raw_innings:
                if isinstance(inn, dict) and inn.get("number") is not None:
                    innings_numbers.append(int(inn["number"]))
        if live_resp.get("live_inning_number") is not None:
            cur_inn = int(live_resp["live_inning_number"])
            if cur_inn not in innings_numbers:
                innings_numbers.append(cur_inn)

        if innings_numbers:
            target_innings = sorted({i for i in innings_numbers if 1 <= i <= 4})
        else:
            # Probe sequentially up to format ceiling (4 for Test, 2 otherwise), stopping on empty/stale repeat
            target_innings = [1, 2, 3, 4] if match_format == "TEST" else [1, 2]

        from pitchiq.engine.commentary_parser import commentary_parser

        all_deliveries: List[CanonicalDelivery] = []
        new_deliveries: List[CanonicalDelivery] = []
        seen_keys: Set[tuple] = set()
        last_raw_data: Dict[str, Any] = live_data if isinstance(live_data, dict) else {}
        ball_seq = 0

        for inn_num in target_innings:
            data = await loop.run_in_executor(
                None, self._http_get, f"matches/{raw_id}/innings/{inn_num}/commentary", None
            )
            if isinstance(data, dict):
                last_raw_data = data
            resp = (data or {}).get("response") or {}
            comms = [c for c in (resp.get("commentaries") or []) if c.get("event") == "ball" or c.get("ball") is not None]
            if not comms:
                if not innings_numbers and inn_num > 1:
                    break
                continue
            # If probing without /live metadata and endpoint returned a different innings' payload, stop
            if not innings_numbers and inn_num > 1:
                first_inn = comms[0].get("innings")
                if first_inn is not None and int(first_inn) != inn_num:
                    break

            inn_fmt = _normalize_cricket_format(resp.get("format_str") or match_format)
            for item in comms:
                item_inn = int(item.get("innings", inn_num) or inn_num)
                item_over = int(item.get("over", 0) or 0)
                item_ball = max(1, int(item.get("ball", 1) or 1))
                comm_text = str(item.get("commentary") or "")
                dedup_key = (item_inn, item_over, item_ball, str(item.get("batsman_name") or ""), comm_text)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                ball_seq += 1
                intel = commentary_parser.parse(comm_text)
                runs_val = int(item.get("run", 0) or 0)
                extra_type = ""
                runs_extras = 0
                runs_batter = runs_val
                if item.get("wideball"):
                    extra_type = "wide"
                    runs_extras = max(1, runs_val)
                    runs_batter = 0
                elif item.get("noball"):
                    extra_type = "noball"
                    runs_extras = 1
                    runs_batter = max(0, runs_val - 1)
                is_wicket = bool(item.get("wicket_batsman_id") or item.get("how_out"))
                batter_name = str(item.get("batsman_name") or "Striker")
                bowler_name = str(item.get("bowler_name") or "Bowler")

                delivery = CanonicalDelivery(
                    match_id=norm_id,
                    provider="ENTITY_SPORTS",
                    format=inn_fmt,
                    innings=item_inn,
                    over=item_over,
                    ball=item_ball,
                    ball_seq=ball_seq,
                    is_legal=extra_type not in ("wide", "noball"),
                    batter=batter_name,
                    bowler=bowler_name,
                    non_striker=str(item.get("non_striker_name") or "Non-Striker"),
                    batter_hand=_normalize_batter_hand(item.get("batting_style") or item.get("batter_hand")),
                    bowler_type=_normalize_bowler_type(item.get("bowling_style") or item.get("bowler_type")),
                    runs_batter=runs_batter,
                    runs_extras=runs_extras,
                    total_runs=runs_batter + runs_extras,
                    extra_type=extra_type,
                    is_wicket=is_wicket,
                    wicket_kind=str(item.get("how_out") or (intel.get("dismissal_kind") or "")),
                    dismissed_player=batter_name if is_wicket else "",
                    fielders_involved=[intel["fielder_involved"]] if intel.get("fielder_involved") else [],
                    shot_type=intel.get("shot_type"),
                    shot_zone=intel.get("shot_zone"),
                    pitch_line=intel.get("pitch_line"),
                    pitch_length=intel.get("pitch_length"),
                    commentary=comm_text or None,
                    speed_kmh=None,
                    timestamp=time.time(),
                )
                all_deliveries.append(delivery)
                if ball_seq > since_seq:
                    new_deliveries.append(delivery)

        delay_ms = (time.perf_counter() - t0) * 1000.0
        if not all_deliveries:
            return []
        return self._finalize_ball_fetch(norm_id, all_deliveries, new_deliveries, last_raw_data, delay_ms)

    async def stream(self, match_id: Optional[str] = None) -> AsyncGenerator[CanonicalDelivery, None]:
        target_id = match_id or self.active_match_id
        if not target_id:
            matches = await self.discover_live_matches()
            if not matches:
                return
            target_id = matches[0].match_id
            self.active_match_id = target_id
        seen_ids: Set[str] = set()
        last_seq = 0
        while self.is_connected and self._running:
            try:
                for d in await self.fetch_ball_by_ball(target_id, since_seq=last_seq):
                    if d.event_id not in seen_ids:
                        seen_ids.add(d.event_id)
                        last_seq = max(last_seq, d.ball_seq)
                        yield d
            except Exception as e:
                self.last_error = f"Entity Sports stream exception: {e}"
            await asyncio.sleep(4.0)

    async def close(self):
        self._running = False
        self.is_connected = False


class CricinfoRssAdapter(BaseProviderAdapter):
    """
    Zero-key public ESPNcricinfo RSS live scores feed (https://static.cricinfo.com/rss/livescores.xml).
    Source & Terms: ESPNcricinfo RSS ((c) Cricinfo); personal/analytical display only, no commercial redistribution.
    Update Rate: Upstream feed advertises <ttl>2</ttl> (~2 minutes); default client poll_interval=20.0s.
    Honest scope: scores only, not ball-by-ball (RSS_SCORE_ONLY; no individual delivery commentary).
    """

    def __init__(self, feed_url: str = "https://static.cricinfo.com/rss/livescores.xml", poll_interval: float = 20.0, mock_xml: Optional[str] = None):
        super().__init__(provider_id="PUBLIC_RSS", name="ESPNcricinfo Public Live RSS", is_simulated=False, badge="RSS_SCORE_ONLY")
        self.feed_url = feed_url
        self.poll_interval = max(5.0, float(poll_interval))
        self.mock_xml = mock_xml
        self._running = False
        self.active_match_id: Optional[str] = None
        self._match_formats: Dict[str, str] = {}
        self._cached_items: Dict[str, Dict[str, Any]] = {}

    async def connect(self) -> bool:
        self.is_connected = True
        self._running = True
        return True

    def _fetch_xml(self) -> Optional[str]:
        if self.mock_xml is not None:
            return self.mock_xml() if callable(self.mock_xml) else self.mock_xml
        try:
            req = urllib.request.Request(self.feed_url, headers={"User-Agent": "PitchIQ-CricketPlatform/2.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.last_sync_time = time.time()
                return resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            self.last_error = str(e)
            return None

    @staticmethod
    def _parse_team_and_score(side_text: str) -> Dict[str, Any]:
        is_batting = "*" in side_text
        cleaned = side_text.replace("*", "").strip()
        m = re.match(r"^(.*?)\s+(\d+(?:/\d+)?(?:\s*&\s*\d+(?:/\d+)?)*)$", cleaned)
        if not m:
            return {"team": cleaned or "Unknown Team", "runs": 0, "wickets": 0, "is_batting": is_batting, "score_str": ""}
        team_name = m.group(1).strip()
        score_str = m.group(2).strip()
        last_score = score_str.split("&")[-1].strip()
        if "/" in last_score:
            r_s, w_s = last_score.split("/", 1)
            runs = int(r_s)
            wkts = min(10, int(w_s))
        else:
            runs = int(last_score)
            wkts = 0
        return {"team": team_name, "runs": runs, "wickets": wkts, "is_batting": is_batting, "score_str": score_str}

    def _parse_rss(self, xml_str: str) -> List[Dict[str, Any]]:
        if not xml_str:
            return []
        root = ET.fromstring(xml_str)
        items: List[Dict[str, Any]] = []
        for idx, el in enumerate(root.findall("./channel/item")):
            title = (el.findtext("title") or "").strip()
            link = (el.findtext("link") or "").strip()
            guid = (el.findtext("guid") or link).strip()
            m_id = re.search(r"/match/(\d+)", guid or link)
            raw_id = m_id.group(1) if m_id else f"item_{idx}"
            parts = re.split(r"\s+v\s+", title, maxsplit=1)
            left = self._parse_team_and_score(parts[0]) if parts else {"team": title, "runs": 0, "wickets": 0, "is_batting": False, "score_str": ""}
            right = self._parse_team_and_score(parts[1]) if len(parts) > 1 else {"team": "Opponent", "runs": 0, "wickets": 0, "is_batting": False, "score_str": ""}
            active = left if left["is_batting"] else (right if right["is_batting"] else left)
            fmt = "TEST" if "&" in title else "T20"
            items.append({
                "match_id": f"rss_{raw_id}",
                "provider_match_id": raw_id,
                "title": title,
                "link": link,
                "format": fmt,
                "team1": left["team"],
                "team2": right["team"],
                "batting_team": active["team"],
                "runs": active["runs"],
                "wickets": active["wickets"],
                "score_str": title,
            })
        return items

    async def discover_live_matches(self) -> List[CanonicalMatch]:
        loop = asyncio.get_event_loop()
        xml_str = await loop.run_in_executor(None, self._fetch_xml)
        parsed = self._parse_rss(xml_str or "")
        matches: List[CanonicalMatch] = []
        for item in parsed:
            self._cached_items[item["match_id"]] = item
            matches.append(CanonicalMatch(
                match_id=item["match_id"],
                provider="PUBLIC_RSS",
                provider_match_id=item["provider_match_id"],
                format=item["format"],
                competition=f"Public Live Score RSS ({item['title']})",
                series_name=item["title"],
                venue="Public RSS (Venue Not Provided)",
                team1=item["team1"],
                team2=item["team2"],
                date=time.strftime("%Y-%m-%d"),
                match_status="LIVE" if "*" in item["title"] else "SCHEDULED",
            ))
        return matches

    async def fetch_match_details(self, match_id: str) -> Optional[CanonicalMatch]:
        matches = await self.discover_live_matches()
        for m in matches:
            if m.match_id == match_id or m.provider_match_id == match_id.replace("rss_", ""):
                return m
        return None

    async def fetch_scorecard(self, match_id: str) -> Optional[Dict[str, Any]]:
        if match_id not in self._cached_items:
            await self.discover_live_matches()
        item = self._cached_items.get(match_id)
        if not item:
            return None
        return {
            "source": "PUBLIC_RSS",
            "title": item["title"],
            "totals": {"R": item["runs"], "W": item["wickets"], "O": 0.0},
            "scope": "scores only, not ball-by-ball",
            "note": "Public RSS provides scores only, not ball-by-ball (upstream TTL 2 min, (c) Cricinfo terms).",
        }

    async def stream(self, match_id: Optional[str] = None) -> AsyncGenerator[CanonicalDelivery, None]:
        target_id = match_id or self.active_match_id
        last_title: Optional[str] = None
        seq = 0
        while self.is_connected and self._running:
            await self.discover_live_matches()
            item = self._cached_items.get(target_id) if target_id else None
            if item and item["title"] != last_title:
                last_title = item["title"]
                seq += 1
                yield CanonicalDelivery(
                    match_id=item["match_id"],
                    provider="PUBLIC_RSS",
                    format=item["format"],
                    innings=1,
                    over=0,
                    ball=1,
                    ball_seq=seq,
                    is_legal=False,
                    batter=f"{item['batting_team']} (RSS Summary)",
                    bowler="Opposition (RSS Summary)",
                    runs_batter=0,
                    runs_extras=0,
                    total_runs=0,
                    current_score=item["runs"],
                    wickets=item["wickets"],
                    commentary=f"[RSS_SCORE_ONLY] {item['title']}",
                    speed_kmh=None,
                    timestamp=time.time(),
                )
            await asyncio.sleep(self.poll_interval)

    async def close(self):
        self._running = False
        self.is_connected = False


class ReplayAdapter(BaseProviderAdapter):
    """
    Replays historical match deliveries with configurable pacing across IPL, T20, ODI, and TEST.
    Serves as the testing, simulation, and unseen holdout evaluation engine.
    Provenance: REPLAY / HISTORICAL (never claimed as real-time).
    """

    FORMAT_FILES = {
        "IPL": "deliveries.parquet",
        "T20": "deliveries_t20.parquet",
        "ODI": "deliveries_odi.parquet",
        "TEST": "deliveries_test.parquet",
    }

    def __init__(self, match_id: Optional[str] = None, speed_multiplier: float = 1.0, base_delay: float = 2.5, format_name: str = "T20"):
        super().__init__(provider_id="REPLAY", name="Historical Replay Engine", is_simulated=True, badge="REPLAY")
        self.raw_selector_id = match_id
        self.format_name = format_name.upper().strip() if format_name else "T20"
        self.match_id = match_id
        if match_id and str(match_id).startswith("sim_"):
            parts = str(match_id).split("_", 2)
            if len(parts) == 3:
                self.format_name = parts[1].upper()
                self.match_id = parts[2]
        elif match_id and str(match_id).startswith("replay_"):
            self.match_id = str(match_id)[len("replay_"):]
            self.format_name = "IPL"

        self.speed_multiplier = max(0.1, speed_multiplier)
        self.base_delay = base_delay
        self.deliveries: List[Dict[str, Any]] = []
        self.current_idx = 0
        self._running = False
        self.match_venue: str = "Unknown Venue"
        self.match_teams: List[str] = []

    async def connect(self) -> bool:
        try:
            import pandas as pd
            d_df = pd.DataFrame()
            deliv_file = self.FORMAT_FILES.get(self.format_name, "deliveries.parquet")
            parquet_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", deliv_file)

            if os.path.exists(parquet_path):
                p_con = duckdb.connect(database=":memory:")
                try:
                    if not self.match_id:
                        row = p_con.execute(
                            "SELECT match_id FROM read_parquet(?) ORDER BY season DESC, date DESC LIMIT 1",
                            [parquet_path],
                        ).fetchone()
                        if row:
                            self.match_id = str(row[0])
                    d_df = p_con.execute(
                        "SELECT * FROM read_parquet(?) WHERE CAST(match_id AS VARCHAR) = ? ORDER BY innings ASC, over ASC, ball ASC",
                        [parquet_path, str(self.match_id)],
                    ).df()
                finally:
                    p_con.close()

            if d_df.empty and os.path.exists(DUCKDB_PATH):
                con = duckdb.connect(DUCKDB_PATH, read_only=True)
                if not self.match_id:
                    row = con.execute("""
                        SELECT match_id FROM matches 
                        WHERE season >= 2023 
                        ORDER BY date DESC LIMIT 1
                    """).fetchone()
                    self.match_id = str(row[0]) if row else "1082591"

                d_df = con.execute(
                    "SELECT * FROM deliveries WHERE match_id = ? ORDER BY innings ASC, over ASC, ball ASC",
                    [self.match_id]
                ).df()
                con.close()

            if d_df.empty:
                return False

            self.deliveries = d_df.to_dict(orient="records")
            first = self.deliveries[0]
            self.match_venue = str(first.get("venue", "Unknown Venue"))
            teams = sorted({str(first.get("batting_team", "")), str(first.get("bowling_team", ""))} - {""})
            self.match_teams = teams
            self.current_idx = 0
            self.is_connected = True
            self._running = True
            return True
        except Exception as e:
            self.last_error = f"ReplayAdapter connection failed: {e}"
            return False

    async def discover_live_matches(self) -> List[CanonicalMatch]:
        """Provides replayable matches from the DuckDB store."""
        try:
            con = duckdb.connect(DUCKDB_PATH, read_only=True)
            rows = con.execute("""
                SELECT match_id, season, date, venue, team1, team2, winner 
                FROM matches 
                ORDER BY date DESC LIMIT 5
            """).fetchall()
            con.close()

            matches = []
            for r in rows:
                matches.append(CanonicalMatch(
                    match_id=f"replay_{r[0]}",
                    provider="REPLAY",
                    provider_match_id=str(r[0]),
                    format="T20",
                    competition="Indian Premier League (Replay)",
                    series_name=f"IPL {r[1]}",
                    venue=str(r[3]),
                    team1=str(r[4]),
                    team2=str(r[5]),
                    date=str(r[2]),
                    match_status="REPLAY"
                ))
            return matches
        except Exception:
            return []

    async def stream(self) -> AsyncGenerator[CanonicalDelivery, None]:
        while self._running and self.current_idx < len(self.deliveries):
            raw = self.deliveries[self.current_idx]
            self.current_idx += 1

            def _safe_int(key: str, default: int = 0) -> int:
                val = raw.get(key, default)
                if val is None or (isinstance(val, float) and val != val):
                    return default
                return int(val)

            def _safe_float(key: str, default: float = 0.0) -> float:
                val = raw.get(key, default)
                if val is None or (isinstance(val, float) and val != val):
                    return default
                return float(val)

            fmt_val = self.format_name if self.format_name in ("IPL", "T20", "ODI", "TEST") else str(raw.get("format", "T20")).upper()
            balls_rem = min(1000, max(0, _safe_int("balls_remaining", 120)))
            wkts_val = min(10, max(0, _safe_int("wickets", 0)))
            over_val = min(400, max(0, _safe_int("over", 0)))
            ball_val = min(20, max(1, _safe_int("ball", 1)))

            delivery = CanonicalDelivery(
                match_id=str(raw.get("match_id", self.match_id)),
                provider="REPLAY",
                format=fmt_val,
                ball_seq=self.current_idx,
                innings=min(4, max(1, _safe_int("innings", 1))),
                over=over_val,
                ball=ball_val,
                is_legal=bool(_safe_int("outcome_class", 0) != 8),
                batter=str(raw.get("batter") or "Striker"),
                bowler=str(raw.get("bowler") or "Bowler"),
                non_striker=str(raw.get("non_striker") or "Non-Striker"),
                runs_batter=min(6, max(0, _safe_int("batter_runs", 0))),
                runs_extras=min(10, max(0, _safe_int("extra_runs", 0))),
                total_runs=min(12, max(0, _safe_int("total_runs", 0))),
                is_wicket=bool(_safe_int("is_wicket", 0)),
                wicket_kind=str(raw.get("wicket_kind") or ""),
                dismissed_player=str(raw.get("dismissed_player") or ""),
                batter_hand=str(raw.get("batter_hand") or "RHB"),
                bowler_type=str(raw.get("bowler_type") or "Right-arm Pace"),
                current_score=max(0, _safe_int("current_score", 0)),
                wickets=wkts_val,
                balls_remaining=balls_rem,
                target=max(0, _safe_int("target", 0)),
                runs_needed=max(0, _safe_int("runs_needed", 0)),
                crr=max(0.0, _safe_float("crr", 0.0)),
                rrr=max(0.0, _safe_float("rrr", 0.0)),
                phase=str(raw.get("phase") or "middle"),
                timestamp=time.time()
            )

            yield delivery
            sleep_time = self.base_delay / self.speed_multiplier
            await asyncio.sleep(sleep_time)

    async def close(self):
        self._running = False
        self.is_connected = False


class ManualScorerAdapter(BaseProviderAdapter):
    """
    Live match scorer adapter. Allows users or analysts to manually input
    deliveries ball-by-ball for any active live cricket match, with full
    undo/edit correction replay, innings transitions, and SQLite persistence.
    Integrated with MatchStateManager for full MCC cricket law enforcement.
    """

    def __init__(
        self,
        match_id: str = "LIVE_MATCH_01",
        target: int = 0,
        format: str = "T20",
        team1: str = "Home XI",
        team2: str = "Visitors XI",
        venue: str = "Academy Ground",
        persist: bool = False,
    ):
        super().__init__(provider_id="MANUAL", name="PitchIQ Manual Scorer", is_simulated=False, badge="LIVE")
        self.match_id = match_id
        self.target = target
        self.format = str(format or "T20").upper()
        self.team1 = team1
        self.team2 = team2
        self.venue = venue
        self.persist = persist
        self.queue: asyncio.Queue[CanonicalDelivery] = asyncio.Queue()
        self._running = False
        self.action_log: List[Dict[str, Any]] = []

        # State tracking via MatchStateManager
        self.state_mgr = MatchStateManager(
            match_id=match_id,
            format=self.format,
            target=target,
            team1=team1,
            team2=team2,
            venue=venue,
        )

    def _persist_state(self) -> None:
        if not self.persist:
            return
        from pitchiq.engine.persistence import runtime_store
        sc = self.state_mgr.get_full_scorecard()
        runtime_store.save_scored_match({
            "match_id": self.match_id,
            "format": self.format,
            "team1": self.team1,
            "team2": self.team2,
            "venue": self.venue,
            "target": self.state_mgr.target,
            "current_innings": self.state_mgr.innings,
            "status": "COMPLETED" if self.state_mgr.is_completed else "IN_PROGRESS",
            "actions": self.action_log,
            "summary": {
                "score": f"{self.state_mgr.current_score}/{self.state_mgr.wickets}",
                "overs": f"{self.state_mgr.over}.{self.state_mgr.ball}",
                "innings": sc.get("innings", []),
            },
        })

    def _replay_action_log(self) -> List[CanonicalDelivery]:
        """Reconstructs MatchStateManager deterministically from action_log after undo/edit."""
        self.state_mgr = MatchStateManager(
            match_id=self.match_id,
            format=self.format,
            target=self.target,
            team1=self.team1,
            team2=self.team2,
            venue=self.venue,
        )
        rebuilt: List[CanonicalDelivery] = []
        for act in self.action_log:
            if act.get("kind") == "NEXT_INNINGS":
                self.state_mgr.start_next_innings(target=act.get("target"))
            elif act.get("kind") == "BALL":
                params = dict(act.get("params") or {})
                d = self.state_mgr.process_delivery(**params)
                rebuilt.append(d)
        return rebuilt

    # Expose attributes for backward compatibility
    @property
    def innings(self) -> int:
        return self.state_mgr.innings

    @property
    def over(self) -> int:
        return self.state_mgr.over

    @property
    def ball(self) -> int:
        return self.state_mgr.ball

    @property
    def current_score(self) -> int:
        return self.state_mgr.current_score

    @property
    def wickets(self) -> int:
        return self.state_mgr.wickets

    @property
    def legal_balls(self) -> int:
        return self.state_mgr.legal_balls

    async def connect(self) -> bool:
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except Exception:
                break
        self.is_connected = True
        self._running = True
        return True

    def submit_ball(
        self,
        batter: str,
        bowler: str,
        runs_batter: int = 0,
        extra_runs: int = 0,
        extra_type: Optional[str] = None,
        is_wicket: bool = False,
        wicket_kind: str = "",
        dismissed_player: str = "",
        non_striker: Optional[str] = None,
        batter_hand: str = "RHB",
        bowler_type: str = "Right-arm Pace",
        speed_kmh: Optional[float] = None,
        new_batter: Optional[str] = None,
        shot_type: Optional[str] = None,
        shot_zone: Optional[str] = None,
        pitch_line: Optional[str] = None,
        pitch_length: Optional[str] = None,
        commentary: Optional[str] = None,
        enqueue: bool = True,
    ) -> CanonicalDelivery:
        """
        Processes a ball submitted via UI or CLI scorer.
        Guarantees correct legal ball counting, extras attribution, and strike rotation.
        """
        params = {
            "batter": batter,
            "bowler": bowler,
            "runs_batter": runs_batter,
            "extra_runs": extra_runs,
            "extra_type": extra_type,
            "is_wicket": is_wicket,
            "wicket_kind": wicket_kind,
            "dismissed_player": dismissed_player,
            "non_striker": non_striker,
            "batter_hand": batter_hand,
            "bowler_type": bowler_type,
            "speed_kmh": speed_kmh,
            "new_batter": new_batter,
            "shot_type": shot_type,
            "shot_zone": shot_zone,
            "pitch_line": pitch_line,
            "pitch_length": pitch_length,
            "commentary": commentary,
        }
        self.action_log.append({"kind": "BALL", "params": params})
        delivery = self.state_mgr.process_delivery(**params)
        self._persist_state()
        if enqueue:
            self.queue.put_nowait(delivery)
        return delivery

    def record_last_win_prob(self, win_prob: Optional[float]) -> None:
        """Attaches simulation win_probability to the latest BALL action for saved coach turning-point analysis."""
        if win_prob is None:
            return
        for i in range(len(self.action_log) - 1, -1, -1):
            if self.action_log[i].get("kind") == "BALL":
                self.action_log[i]["win_probability"] = float(win_prob)
                self._persist_state()
                break

    def undo_last_ball(self) -> Dict[str, Any]:
        """Removes the last recorded delivery and deterministically replays prior state."""
        last_ball_pos = -1
        for i in range(len(self.action_log) - 1, -1, -1):
            if self.action_log[i].get("kind") == "BALL":
                last_ball_pos = i
                break
        if last_ball_pos < 0:
            raise ValueError("No deliveries recorded to undo.")
        removed = self.action_log.pop(last_ball_pos)
        rebuilt = self._replay_action_log()
        self._persist_state()
        return {"removed": removed, "deliveries": rebuilt, "scorecard": self.state_mgr.get_full_scorecard()}

    def edit_ball(self, ball_index: int, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Edits the 1-based Nth recorded delivery and replays the full match state."""
        ball_positions = [i for i, a in enumerate(self.action_log) if a.get("kind") == "BALL"]
        if ball_index < 1 or ball_index > len(ball_positions):
            raise IndexError(f"Delivery index {ball_index} out of range (1..{len(ball_positions)}).")
        act_idx = ball_positions[ball_index - 1]
        params = dict(self.action_log[act_idx].get("params") or {})
        allowed_keys = {
            "batter", "bowler", "runs_batter", "extra_runs", "extra_type",
            "is_wicket", "wicket_kind", "dismissed_player", "non_striker",
            "batter_hand", "bowler_type", "speed_kmh", "new_batter",
            "shot_type", "shot_zone", "pitch_line", "pitch_length", "commentary",
        }
        for k, v in updates.items():
            if k in allowed_keys and v is not None:
                params[k] = v
        self.action_log[act_idx]["params"] = params
        rebuilt = self._replay_action_log()
        self._persist_state()
        return {"edited_index": ball_index, "deliveries": rebuilt, "scorecard": self.state_mgr.get_full_scorecard()}

    def start_next_innings(self, target: Optional[int] = None) -> Dict[str, Any]:
        """Advances to the next innings (e.g. target chase) and records checkpoint."""
        self.action_log.append({"kind": "NEXT_INNINGS", "target": target})
        self.state_mgr.start_next_innings(target=target)
        self._persist_state()
        return self.state_mgr.get_full_scorecard()

    def swap_strike(self) -> Dict[str, Any]:
        """Swaps active striker and non-striker manually without scoring a delivery."""
        self.state_mgr.striker, self.state_mgr.non_striker = (
            self.state_mgr.non_striker,
            self.state_mgr.striker,
        )
        return self.state_mgr.get_full_scorecard()

    def load_from_store(self, match_id: str) -> List[CanonicalDelivery]:
        """Restores a previously persisted grassroots match from RuntimeStore."""
        from pitchiq.engine.persistence import runtime_store
        saved = runtime_store.get_scored_match(match_id)
        if not saved:
            raise KeyError(f"Saved match '{match_id}' not found.")
        self.match_id = saved["match_id"]
        self.format = saved["format"]
        self.team1 = saved["team1"]
        self.team2 = saved["team2"]
        self.venue = saved["venue"]
        self.target = int(saved.get("target") or 0)
        self.action_log = list(saved.get("actions") or [])
        return self._replay_action_log()

    async def stream(self) -> AsyncGenerator[CanonicalDelivery, None]:
        while self._running:
            try:
                delivery = await asyncio.wait_for(self.queue.get(), timeout=1.0)
                yield delivery
            except asyncio.TimeoutError:
                continue

    async def close(self):
        self._running = False
        self.is_connected = False


class HttpPollAdapter(FeedAdapter):
    """
    Template adapter for polling external REST cricket score APIs.
    Users supply their own API URL, authentication header, and field mappings.
    Parses live JSON payloads into validated CanonicalDelivery events with deduplication.
    """

    def __init__(
        self,
        endpoint_url: str,
        poll_interval: float = 10.0,
        headers: Optional[Dict[str, str]] = None,
        field_mapping: Optional[Dict[str, str]] = None,
        mock_client: Optional[Any] = None
    ):
        super().__init__(name="HttpPollAdapter")
        self.endpoint_url = endpoint_url
        self.poll_interval = poll_interval
        self.headers = headers or {}
        self.field_mapping = field_mapping or {}
        self.mock_client = mock_client
        self._running = False
        self.seen_events: Set[str] = set()

    async def connect(self) -> bool:
        if not self.mock_client and (not self.endpoint_url or not self.endpoint_url.startswith("http")):
            print("HttpPollAdapter: invalid or unset endpoint URL.")
            return False
        self.is_connected = True
        self._running = True
        return True

    def _fetch_data(self) -> Optional[Dict[str, Any]]:
        if self.mock_client:
            return self.mock_client(self.endpoint_url)
        try:
            req = urllib.request.Request(self.endpoint_url, headers=self.headers)
            with urllib.request.urlopen(req, timeout=5) as response:
                return json.loads(response.read().decode())
        except Exception as e:
            print(f"HttpPollAdapter polling error: {e}")
            return None

    def _extract_delivery(self, payload: Dict[str, Any]) -> Optional[CanonicalDelivery]:
        if not payload or not isinstance(payload, dict):
            return None

        # Traverse container if present
        data = payload.get("delivery") or payload.get("live_match") or payload

        fm = self.field_mapping
        match_id = str(data.get(fm.get("match_id", "match_id"), "http_match_01"))
        innings = int(data.get(fm.get("innings", "innings"), 1))
        over = int(data.get(fm.get("over", "over"), 0))
        ball = int(data.get(fm.get("ball", "ball"), 1))
        ball_seq = int(data.get(fm.get("ball_seq", "event_seq"), over * 6 + ball))
        batter = str(data.get(fm.get("batter", "striker"), data.get("batter", "Striker")))
        bowler = str(data.get(fm.get("bowler", "bowler"), "Bowler"))
        non_striker = str(data.get(fm.get("non_striker", "non_striker"), "Non-Striker"))
        runs_batter = int(data.get(fm.get("runs_batter", "runs_scored"), data.get("runs_batter", 0)))
        extra_runs = int(data.get(fm.get("extra_runs", "extras"), 0))
        extra_type = str(data.get(fm.get("extra_type", "extra_type"), "") or "")
        is_wicket = bool(data.get(fm.get("is_wicket", "is_wicket"), False))
        wicket_kind = str(data.get(fm.get("wicket_kind", "wicket_type"), "") or "")
        current_score = int(data.get(fm.get("current_score", "current_score"), 0))
        wickets = int(data.get(fm.get("wickets", "wickets"), 0))
        raw_speed = data.get(fm.get("speed_kmh", "speed_kmh"))
        speed_kmh = float(raw_speed) if raw_speed is not None else None

        norm_extra = extra_type.lower()
        is_legal = not ("wide" in norm_extra or "noball" in norm_extra or "no-ball" in norm_extra)

        return CanonicalDelivery(
            match_id=match_id,
            provider="HTTP_POLL",
            format="T20",
            innings=innings,
            over=over,
            ball=ball,
            ball_seq=ball_seq,
            is_legal=is_legal,
            batter=batter,
            bowler=bowler,
            non_striker=non_striker,
            batter_hand="RHB",
            bowler_type="Right-arm Pace",
            runs_batter=runs_batter,
            runs_extras=extra_runs,
            total_runs=runs_batter + extra_runs,
            extra_type=extra_type,
            is_wicket=is_wicket,
            wicket_kind=wicket_kind,
            dismissed_player=batter if is_wicket else "",
            current_score=current_score,
            wickets=wickets,
            speed_kmh=speed_kmh,
            timestamp=time.time()
        )

    async def stream(self) -> AsyncGenerator[CanonicalDelivery, None]:
        loop = asyncio.get_event_loop()
        while self.is_connected and self._running:
            raw_data = await loop.run_in_executor(None, self._fetch_data)
            if raw_data:
                delivery = self._extract_delivery(raw_data)
                if delivery and delivery.event_id not in self.seen_events:
                    self.seen_events.add(delivery.event_id)
                    yield delivery
            await asyncio.sleep(self.poll_interval)

    async def close(self):
        self._running = False
        self.is_connected = False


class AdapterRegistry:
    """
    Central provider registry managing active feed adapters and fallbacks.
    Inspects environment variables to configure live API providers.
    """

    def __init__(self):
        self.adapters: Dict[str, BaseProviderAdapter] = {
            "CRICDATA": CricketDataOrgAdapter(),
            "SPORTMONKS": SportmonksAdapter(),
            "CRICBUZZ": RapidApiCricbuzzAdapter(),
            "ENTITY_SPORTS": EntitySportsAdapter(),
            "PUBLIC_RSS": CricinfoRssAdapter(),
            "MANUAL": ManualScorerAdapter(),
            "REPLAY": ReplayAdapter()
        }

    def get_adapter(self, provider_id: str) -> Optional[BaseProviderAdapter]:
        return self.adapters.get(provider_id.upper())

    def register_adapter(self, provider_id: str, adapter: BaseProviderAdapter):
        """Registers or overrides an adapter for a provider key (used for custom configurations or tests)."""
        self.adapters[provider_id.upper()] = adapter

    def get_status_report(self) -> List[Dict[str, Any]]:
        """Returns health and connectivity report for all registered providers."""
        report = []
        for pid, ad in self.adapters.items():
            report.append({
                "provider_id": pid,
                "name": ad.name,
                "badge": ad.badge,
                "is_simulated": ad.is_simulated,
                "is_connected": ad.is_connected,
                "last_error": getattr(ad, "last_error", None),
                "last_sync": getattr(ad, "last_sync_time", 0.0),
                "match_telemetry": ad.get_match_telemetry() if hasattr(ad, "get_match_telemetry") else {},
            })
        return report

    def has_configured_live_provider(self) -> bool:
        """Returns True if at least one credentialed live cricket provider has API keys configured."""
        for pid, ad in self.adapters.items():
            if not ad.is_simulated and pid != "PUBLIC_RSS":
                if getattr(ad, "api_key", None) or getattr(ad, "api_token", None) or getattr(ad, "mock_client", None):
                    return True
        return False

    async def discover_all_live_matches(self) -> List[CanonicalMatch]:
        """
        Polls configured credentialed live providers and aggregates genuine active matches.
        Never silently falls back to replay or simulated fixtures.
        """
        aggregated: List[CanonicalMatch] = []
        for pid, ad in self.adapters.items():
            if not ad.is_simulated and pid != "PUBLIC_RSS":
                try:
                    connected = await ad.connect()
                    if connected:
                        matches = await ad.discover_live_matches()
                        aggregated.extend([m for m in matches if m.match_status == "LIVE"])
                except Exception as e:
                    ad.last_error = str(e)

        return aggregated

    async def discover_public_rss_matches(self) -> List[CanonicalMatch]:
        """Discovers live match score headlines from the zero-key public RSS feed."""
        rss = self.adapters.get("PUBLIC_RSS")
        if not rss:
            return []
        await rss.connect()
        return await rss.discover_live_matches()

    async def get_replay_matches(self) -> List[CanonicalMatch]:
        """Discovers historical matches from DuckDB store for Replay mode."""
        replay_ad = self.adapters["REPLAY"]
        return await replay_ad.discover_live_matches()


adapter_registry = AdapterRegistry()
