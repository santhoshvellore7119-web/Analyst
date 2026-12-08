# PitchIQ – Live Integration Gap Analysis (`LIVE_INTEGRATION_GAP_ANALYSIS.md`)

**Date**: 2026-11-30  
**Status**: Stage 0 Deep Inspection  
**Standard**: Real-time cricket data provider audit, protocol comparison, and gap identification.

---

## 1. Current State vs. Production Real-Time Intelligence

| Dimension | Existing Implementation | Production Target | Gap Severity |
| :--- | :--- | :--- | :---: |
| **Match Discovery** | Hardcoded fixture templates with randomized ball numbers and scores (`live_discovery.py`). | Querying authorized external sports APIs for actual in-progress global fixtures. | **CRITICAL** |
| **Ball Ingestion** | Manual scoring pad (`ManualScorerAdapter`) and historical replay (`ReplayAdapter`). | Automated background polling/streaming worker consuming live ball events from provider. | **CRITICAL** |
| **Delivery Attribution** | Simulates ball speeds ($132-148\text{ km/h}$) with random uniform sampling. | Ingests real bowler pace when provided; otherwise marks as "Estimated/Unavailable". | **HIGH** |
| **Spatial Coordinates** | Hardcoded canvas vectors for pitch landing spots and wagon wheel rays. | Ingests genuine optical ball coordinates if provided; otherwise labels as "Simulated". | **HIGH** |
| **Multi-Format Ingestion** | Ingestion pipeline hardcoded for 20-over T20 matches (120 balls). | Dynamic format state machine supporting 20-over (T20), 50-over (ODI), and 5-day (Test). | **HIGH** |
| **Provider Fault Tolerance** | Basic try/except with unhandled timeouts; stub in `HttpPollAdapter`. | Exponential backoff, retry queues, rate-limit throttling, and stale-feed detection. | **HIGH** |
| **Deduplication & Ordering** | Sequential queue assumed; no event ID hashing. | Idempotent event processor using provider delivery IDs to handle corrections and replays. | **HIGH** |

---

## 2. Evaluation of Candidate Cricket Data Providers

To connect PitchIQ to genuine live cricket feeds, three primary legitimate providers and one open fallback were analyzed:

| Provider | Live Discovery | Ball-by-Ball Feeds | Formats Covered | Rate Limits / Latency | Pricing Tier | Feasibility |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CricketData.org** | **Yes** (Active matches endpoint) | **Yes** (Ball-by-ball commentary and events endpoint) | T20, ODI, Test, IPL | 60 req/min; latency ~2-5s | Free tier available (100 req/day); Paid from \$15/mo | **High (Best for initial live integration)** |
| **Roanuz Cricket API** | **Yes** (Real-time tournament radar) | **Yes** (Live ball-by-ball socket & REST) | Full global coverage (Intl & Domestic) | Sub-second WebSocket; REST rate-limited | Free trial; commercial subscription required | **High (Enterprise broadcast caliber)** |
| **Sportmonks Cricket**| **Yes** (Live scores & fixtures) | **Yes** (Ball-by-ball livescores endpoint) | T20, ODI, Test | REST polling (1-5s update cadence) | Subscription required; free sandbox | **Medium (High data depth, paid tier)** |
| **Cricsheet Open Data** | No (Historical only) | **Yes** (Ball-by-ball historical archives) | IPL, T20I, ODI, Test | No limits (Offline JSON/CSV) | Free (Creative Commons CC BY 4.0) | **Foundational (Perfect for Replay & ML)** |

---

## 3. Gap Analysis: Provider Realities vs. PitchIQ Assumptions

### 3.1. The "Hawk-Eye Coordinates" Myth
- **Existing Assumption**: PitchIQ renders a 3D pitch map, bowling pitch heatmaps, and 8-sector wagon wheels.
- **Provider Reality**: Standard commercial cricket APIs (CricketData.org, Sportmonks, Roanuz, ESPNcricinfo) provide text commentary, runs, extras, and dismissal kinds. They **do NOT supply millimeter 3D Hawk-Eye optical coordinates or radar ball speeds**. Optical ball tracking is proprietary to Hawk-Eye Innovations Ltd and CricViz, and is not redistributed via public APIs.
- **Architectural Solution**:
  1. Clearly label the 3D trajectory simulator and pitch map as **"Physics-Based Numerical Simulation"** rather than claiming real sensor data.
  2. Ground wagon wheel and pitch map views in data when available, and display an explicit **"Estimated / Simulated"** badge when driven by model heuristics.

### 3.2. Delivery Sequence & Out-of-Order Events
- **Existing Assumption**: Deliveries always arrive in strict ascending sequence ($0.1, 0.2, 0.3 \dots$).
- **Provider Reality**: In live sports data:
  - Third-umpire reviews frequently cause DRS reversals (e.g., an LBW decision given Out is overturned to Not Out after 2 minutes).
  - Wides and no-balls do not advance the legal ball count but advance the team score.
  - Network lag can deliver ball 3.2 before ball 3.1.
- **Architectural Solution**:
  - Implement an idempotent **Event Deduplicator & Sorter** using composite keys (`match_id` + `innings` + `over` + `ball_seq`).
  - Maintain an event log to allow rolling back state upon a DRS reversal event.

### 3.3. Multi-Format Match States
- **Existing Assumption**: Match ends when 20 overs elapse or 10 wickets fall.
- **Provider Reality**:
  - Test cricket has 2 innings per team (up to 4 innings total), declarations, follow-ons, session breaks (Lunch, Tea, Stumps), and no ball limit.
  - ODI cricket has 50 overs (300 legal balls) and two mandatory powerplay phases.
  - Rain delays invoke the Duckworth-Lewis-Stern (DLS) method, revising targets and overs dynamically.
- **Architectural Solution**:
  - Introduce format-aware state tracking classes (`T20MatchState`, `ODIMatchState`, `TestMatchState`) in Stage 1 and Stage 4.

---

## 4. Required Provider Adapter Interface (`LiveFeedProvider`)

To ensure PitchIQ never depends on a single brittle API, the system requires a strictly typed abstract provider contract:

```python
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class LiveFeedProvider(ABC):
    """Abstract interface for external cricket data providers."""

    @abstractmethod
    async def get_live_matches(self) -> List[Dict[str, Any]]:
        """Discovers currently active live matches."""
        pass

    @abstractmethod
    async def get_upcoming_matches(self) -> List[Dict[str, Any]]:
        """Retrieves upcoming fixture schedule."""
        pass

    @abstractmethod
    async def get_match_scorecard(self, match_id: str) -> Dict[str, Any]:
        """Retrieves official scorecard and player statistics."""
        pass

    @abstractmethod
    async def stream_deliveries(self, match_id: str) -> AsyncGenerator[CanonicalDelivery, None]:
        """Continuously streams or polls new ball-by-ball deliveries."""
        pass
```

---

## 5. Fault Tolerance & Rate Limiting Strategy

1. **Back-Off & Circuit Breakers**:
   - If a provider returns HTTP 429 (Too Many Requests), enter exponential back-off ($t_{\text{wait}} = 2^k \cdot t_{\text{base}}$) up to a max 60s pause.
   - If a provider returns HTTP 5xx errors for $>3$ consecutive attempts, trip the circuit breaker and display a clear `"Provider Feed Unavailable"` UI badge.
2. **Local Scorecard Reconciliation**:
   - Every 6 balls (after each over), poll the match scorecard to reconcile total score and wickets with the local delivery accumulator.
3. **No Synthetic Fallback in Production**:
   - If a live feed disconnects or fails, PitchIQ must show an explicit reconnection indicator. **It must never silently switch to synthetic random balls.**
