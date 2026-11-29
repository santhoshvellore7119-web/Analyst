"""
PitchIQ Feed Adapter Architecture
Provides pluggable real-time cricket data adapters:
1. ReplayAdapter: High-fidelity historical ball-by-ball streaming with speed multiplier.
2. ManualScorerAdapter: Interactive real-time scorer allowing users to score in-progress live matches.
3. HttpPollAdapter: Configurable template for external REST score APIs with custom field mappings.
"""

from abc import ABC, abstractmethod
import asyncio
import time
import json
import os
import duckdb
from typing import AsyncGenerator, Dict, Any, Optional, List
from pitchiq.data.schema import CanonicalDelivery

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")

class FeedAdapter(ABC):
    """Abstract base class for all PitchIQ live data adapters."""

    def __init__(self, name: str):
        self.name = name
        self.is_connected = False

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


class ReplayAdapter(FeedAdapter):
    """
    Replays historical match deliveries with configurable pacing.
    Serves as the testing, simulation, and demonstration engine.
    """

    def __init__(self, match_id: Optional[str] = None, speed_multiplier: float = 1.0, base_delay: float = 2.5):
        super().__init__(name="ReplayAdapter")
        self.match_id = match_id
        self.speed_multiplier = max(0.1, speed_multiplier)
        self.base_delay = base_delay
        self.deliveries: List[Dict[str, Any]] = []
        self.current_idx = 0
        self._running = False

    async def connect(self) -> bool:
        try:
            con = duckdb.connect(DUCKDB_PATH, read_only=True)
            if not self.match_id:
                # Select a high-stakes match if none specified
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
            self.current_idx = 0
            self.is_connected = True
            self._running = True
            return True
        except Exception as e:
            print(f"ReplayAdapter connection failed: {e}")
            return False

    async def stream(self) -> AsyncGenerator[CanonicalDelivery, None]:
        while self._running and self.current_idx < len(self.deliveries):
            raw = self.deliveries[self.current_idx]
            self.current_idx += 1

            delivery = CanonicalDelivery(
                match_id=str(raw.get("match_id", self.match_id)),
                innings=int(raw.get("innings", 1)),
                over=int(raw.get("over", 0)),
                ball=int(raw.get("ball", 1)),
                batter=str(raw.get("batter", "Striker")),
                bowler=str(raw.get("bowler", "Bowler")),
                non_striker=str(raw.get("non_striker", "Non-Striker")),
                runs_batter=int(raw.get("batter_runs", 0)),
                runs_extras=int(raw.get("extra_runs", 0)),
                total_runs=int(raw.get("total_runs", 0)),
                is_wicket=bool(raw.get("is_wicket", 0)),
                wicket_kind=str(raw.get("wicket_kind", "")),
                dismissed_player=str(raw.get("dismissed_player", "")),
                batter_hand=str(raw.get("batter_hand", "RHB")),
                bowler_type=str(raw.get("bowler_type", "Right-arm Pace")),
                current_score=int(raw.get("current_score", 0)),
                wickets=int(raw.get("wickets", 0)),
                balls_remaining=int(raw.get("balls_remaining", 120)),
                target=int(raw.get("target", 0)),
                runs_needed=int(raw.get("runs_needed", 0)),
                phase=str(raw.get("phase", "middle")),
                timestamp=time.time()
            )

            yield delivery

            # Delay according to speed multiplier
            sleep_time = self.base_delay / self.speed_multiplier
            await asyncio.sleep(sleep_time)

    async def close(self):
        self._running = False
        self.is_connected = False


class ManualScorerAdapter(FeedAdapter):
    """
    Live match scorer adapter. Allows users or analysts to manually input
    deliveries ball-by-ball for any active live cricket match.
    Enables zero-licence live analysis of local games or televised matches.
    """

    def __init__(self, match_id: str = "LIVE_MATCH_01", target: int = 0):
        super().__init__(name="ManualScorerAdapter")
        self.match_id = match_id
        self.target = target
        self.queue: asyncio.Queue[CanonicalDelivery] = asyncio.Queue()
        self._running = False

        # Current live state tracking
        self.innings = 1
        self.over = 0
        self.ball = 0
        self.current_score = 0
        self.wickets = 0
        self.legal_balls = 0

    async def connect(self) -> bool:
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
        batter_hand: str = "RHB",
        bowler_type: str = "Right-arm Pace"
    ) -> CanonicalDelivery:
        """
        Processes a ball submitted by a user via the UI or CLI scorer,
        updates internal match state, and queues it for the live pipeline.
        """
        is_legal = extra_type not in ["wide", "noball"]
        total_runs = runs_batter + extra_runs

        if is_legal:
            self.ball += 1
            self.legal_balls += 1
            if self.ball > 6:
                self.over += 1
                self.ball = 1

        phase = "powerplay" if self.over < 6 else ("middle" if self.over < 15 else "death")
        balls_remaining = max(0, 120 - self.legal_balls)
        runs_needed = max(0, self.target - self.current_score) if self.innings == 2 else 0

        delivery = CanonicalDelivery(
            match_id=self.match_id,
            innings=self.innings,
            over=self.over,
            ball=self.ball if self.ball > 0 else 1,
            batter=batter,
            bowler=bowler,
            runs_batter=runs_batter,
            runs_extras=extra_runs,
            total_runs=total_runs,
            is_wicket=is_wicket,
            wicket_kind=wicket_kind,
            dismissed_player=dismissed_player or (batter if is_wicket else ""),
            batter_hand=batter_hand,
            bowler_type=bowler_type,
            current_score=self.current_score,
            wickets=self.wickets,
            balls_remaining=balls_remaining,
            target=self.target,
            runs_needed=runs_needed,
            phase=phase,
            timestamp=time.time()
        )

        # Update running state
        self.current_score += total_runs
        if is_wicket:
            self.wickets += 1

        self.queue.put_nowait(delivery)
        return delivery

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
    Complies with API provider terms without bundling any unauthorized scraper.
    """

    def __init__(
        self,
        endpoint_url: str,
        poll_interval: float = 10.0,
        headers: Optional[Dict[str, str]] = None,
        field_mapping: Optional[Dict[str, str]] = None
    ):
        super().__init__(name="HttpPollAdapter")
        self.endpoint_url = endpoint_url
        self.poll_interval = poll_interval
        self.headers = headers or {}
        self.field_mapping = field_mapping or {}
        self._running = False
        self.last_ball_id = None

    async def connect(self) -> bool:
        # In open-source repo, verifies URL format
        if not self.endpoint_url or not self.endpoint_url.startswith("http"):
            print("HttpPollAdapter: invalid or unset endpoint URL.")
            return False
        self.is_connected = True
        self._running = True
        return True

    async def stream(self) -> AsyncGenerator[CanonicalDelivery, None]:
        import urllib.request
        while self._running:
            try:
                req = urllib.request.Request(self.endpoint_url, headers=self.headers)
                with urllib.request.urlopen(req, timeout=5) as response:
                    data = json.loads(response.read().decode())
                    # Convert response using user-defined field_mapping
                    # Yield CanonicalDelivery if new ball detected
            except Exception as e:
                print(f"HttpPollAdapter polling error: {e}")
            await asyncio.sleep(self.poll_interval)

    async def close(self):
        self._running = False
        self.is_connected = False
