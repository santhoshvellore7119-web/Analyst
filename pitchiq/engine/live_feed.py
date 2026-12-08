"""
PitchIQ Live Feed Engine & Adaptive Polling Hub
Coordinates real-time data ingestion via pluggable FeedAdapters across four explicit operating modes:
1. REAL_LIVE: Real-time ball-by-ball or scorecard feed from live cricket providers (CricAPI, Cricbuzz).
2. MANUAL_LIVE: Live in-progress match scored by human analyst / scorer via MCC state engine.
3. HISTORICAL_REPLAY: High-fidelity historical ball replay from DuckDB repository.
4. SIMULATED_DEMO: Synthesized demonstration match (explicitly labeled as SIMULATED).

Sub-second ML prediction pipeline, trajectory calculations, and honest provenance broadcasting.
"""

import asyncio
import hashlib
import hmac
import json
import os
import time
import httpx
import numpy as np
from enum import Enum
from typing import Dict, Any, List, Optional, Set
from fastapi import WebSocket

from pitchiq.data.schema import CanonicalDelivery
from pitchiq.data.database import db_manager
from pitchiq.engine.webhook_security import build_pinned_webhook_target
from pitchiq.engine.adapters import (
    FeedAdapter,
    BaseProviderAdapter,
    ReplayAdapter,
    ManualScorerAdapter,
    HttpPollAdapter,
    CricketDataOrgAdapter,
    RapidApiCricbuzzAdapter,
    adapter_registry
)
from pitchiq.engine.state_engine import MatchStateManager
from pitchiq.engine.simulator import simulator
from pitchiq.engine.ball_tracking import ball_tracker
from pitchiq.engine.field_optimizer import field_optimizer
from pitchiq.engine.ai_copilot import ai_copilot
from pitchiq.engine.commentary_parser import commentary_parser
from pitchiq.engine.arbitrator import cross_check_arbitrator, ServiceTier
from pitchiq.engine.recorder import feed_recorder
from pitchiq.engine.analyst_posts import analyst_feed
from pitchiq.engine.accumulator import match_accumulator
from pitchiq.engine.persistence import runtime_store


class OperatingMode(str, Enum):
    REAL_LIVE = "REAL_LIVE"
    MANUAL_LIVE = "MANUAL_LIVE"
    HISTORICAL_REPLAY = "HISTORICAL_REPLAY"
    SIMULATED_DEMO = "SIMULATED_DEMO"


class LiveFeedManager:
    """
    Coordinates active live cricket data feeds with strict provenance labeling.
    Ensures zero fabricated data: external feed failures surface visible error states.
    """

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.operating_mode: OperatingMode = OperatingMode.HISTORICAL_REPLAY
        self.provenance_badge: str = "REPLAY"
        self.adapter: FeedAdapter = ReplayAdapter(speed_multiplier=1.0)
        self.manual_scorer = ManualScorerAdapter(persist=True)
        self.state_mgr: Optional[MatchStateManager] = None
        self.adapter_type: str = "REPLAY"
        self.current_match_id: Optional[str] = None
        self.current_venue: str = "Unknown Venue"
        self.current_format: str = "T20"
        self.current_team1: str = ""
        self.current_team2: str = ""
        self.connection_status: str = "STANDBY"
        self.last_error: Optional[str] = None
        self.is_running: bool = False
        self.interval_seconds: float = 2.5
        self.win_prob_history: List[float] = [50.0]
        self.latency_samples: List[float] = []
        self.last_delivery: Optional[Dict[str, Any]] = None
        self.task: Optional[asyncio.Task] = None
        self._session_seq: int = 0
        self.event_counter: int = 0
        self.start_time: float = time.time()
        self.last_event_timestamp: Optional[float] = None
        self.last_win_prob: float = 0.5
        self.current_lineup: Optional[List[str]] = None
        self.webhooks: List[Dict[str, Any]] = runtime_store.list_webhooks()
        self.alert_history: List[Dict[str, Any]] = []
        self._webhook_transport: Optional[httpx.AsyncBaseTransport] = None

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        current_state = self.get_current_snapshot()
        await websocket.send_json({
            "type": "INITIAL_SNAPSHOT",
            "state": current_state
        })

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)

    async def broadcast(self, payload: Dict[str, Any]):
        dead_connections = set()
        for conn in self.active_connections:
            try:
                await conn.send_json(payload)
            except Exception:
                dead_connections.add(conn)
        self.active_connections.difference_update(dead_connections)

    async def switch_adapter(self, adapter_type: str, **kwargs):
        """
        Switches the active data feed adapter and explicitly updates operating mode & provenance.
        Cancels any running adapter task cleanly and isolates timelines per source session.
        """
        was_running = self.is_running
        self._session_seq += 1
        prev_task = self.task
        self.stop()
        if prev_task and not prev_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(prev_task), timeout=0.5)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass

        if self.adapter:
            await self.adapter.close()

        norm_type = adapter_type.upper().strip()

        if norm_type in ["MANUAL", "MANUAL_LIVE"]:
            self.operating_mode = OperatingMode.MANUAL_LIVE
            self.provenance_badge = "MANUAL"
            self.adapter = self.manual_scorer
            self.adapter_type = "MANUAL"
            self.current_match_id = kwargs.get("match_id") or getattr(self.manual_scorer, "match_id", "LIVE_MATCH_01")
            self.current_format = getattr(self.manual_scorer, "format", "T20")
            self.connection_status = "CONNECTED"
            self.last_error = None
        elif norm_type == "HTTP_POLL":
            url = kwargs.get("url", "")
            self.adapter = HttpPollAdapter(endpoint_url=url)
            self.operating_mode = OperatingMode.REAL_LIVE
            self.provenance_badge = "LIVE"
            self.adapter_type = "HTTP_POLL"
            self.connection_status = "CONNECTED"
            self.last_error = None
        elif norm_type in ["REAL_LIVE", "CRICDATA", "CRICBUZZ", "SPORTMONKS"]:
            provider_id = kwargs.get("provider_id", norm_type).upper()
            target_match_id = kwargs.get("match_id")
            self.current_match_id = target_match_id
            self.operating_mode = OperatingMode.REAL_LIVE
            self.provenance_badge = "LIVE"
            
            chosen_adapter = adapter_registry.get_adapter(provider_id)
            if not chosen_adapter:
                chosen_adapter = CricketDataOrgAdapter()
            
            self.adapter = chosen_adapter
            self.adapter_type = provider_id
            self.connection_status = "CONNECTING"
            self.last_error = None
        elif norm_type in ["SIMULATED", "SIMULATED_DEMO"]:
            self.operating_mode = OperatingMode.SIMULATED_DEMO
            self.provenance_badge = "SIMULATED"
            self.adapter = self.manual_scorer # Demo uses controlled state
            self.adapter_type = "SIMULATED"
            self.connection_status = "CONNECTED"
            self.last_error = None
        else: # Default: HISTORICAL_REPLAY
            match_id = kwargs.get("match_id")
            speed = float(kwargs.get("speed", 1.0))
            fmt_name = str(kwargs.get("format", "T20")).upper()
            self.operating_mode = OperatingMode.HISTORICAL_REPLAY
            self.provenance_badge = "REPLAY"
            self.adapter = ReplayAdapter(match_id=match_id, speed_multiplier=speed, format_name=fmt_name)
            self.adapter_type = "REPLAY"
            self.connection_status = "CONNECTED"
            self.last_error = None

        connected = await self.adapter.connect()
        if not connected:
            self.connection_status = "DISCONNECTED"
            self.last_error = getattr(self.adapter, "last_error", "Failed to connect to feed adapter")
            await self.broadcast({
                "type": "FEED_STATUS",
                "operating_mode": self.operating_mode.value,
                "provenance_badge": self.provenance_badge,
                "connection_status": self.connection_status,
                "error": self.last_error
            })
            return

        if norm_type not in ["MANUAL", "MANUAL_LIVE", "SIMULATED", "SIMULATED_DEMO", "HTTP_POLL", "REAL_LIVE", "CRICDATA", "CRICBUZZ", "SPORTMONKS"]:
            self.current_match_id = getattr(self.adapter, "match_id", match_id)
            self.current_format = getattr(self.adapter, "format_name", "T20")
            self.current_venue = getattr(self.adapter, "match_venue", "Unknown Venue")
            teams = getattr(self.adapter, "match_teams", [])
            self.current_team1 = teams[0] if len(teams) > 0 else ""
            self.current_team2 = teams[1] if len(teams) > 1 else ""

        self.win_prob_history = [50.0]
        self.last_win_prob = 0.5
        self.event_counter = 0
        self.last_delivery = None
        match_accumulator.reset({
            "match_id": self.current_match_id,
            "format": self.current_format,
            "venue": self.current_venue,
            "team1": self.current_team1,
            "team2": self.current_team2,
            "adapter_type": self.adapter_type,
        })
        try:
            asyncio.create_task(asyncio.to_thread(analyst_feed.fetch_public_rss_posts, 4.0, False))
        except Exception:
            pass

        self.connection_status = "CONNECTED"
        if was_running and norm_type not in ["MANUAL", "MANUAL_LIVE"]:
            self.start()

    async def connect_live_match(self, provider_id: str, match_id: str) -> Dict[str, Any]:
        """
        Executes the genuine 8-step live match connection workflow:
        1. Select provider
        2. Establish connection to provider
        3. Retrieve match metadata
        4. Retrieve current scorecard
        5. Retrieve available ball-by-ball history
        6. Initialise the correct match state in MatchStateManager
        7. Start the provider's live update process
        8. Broadcast connection state and events to WebSocket clients
        """
        # Step 1: Select provider
        norm_provider = provider_id.upper().strip()
        adapter = adapter_registry.get_adapter(norm_provider)
        if not adapter:
            raise ValueError(f"Unknown live data provider: {provider_id}")

        # Step 2: Establish connection to provider
        connected = await adapter.connect()
        if not connected:
            self.operating_mode = OperatingMode.REAL_LIVE
            self.provenance_badge = "LIVE"
            self.connection_status = "DISCONNECTED"
            self.last_error = getattr(adapter, "last_error", f"Failed to connect to {norm_provider}")
            await self.broadcast({
                "type": "FEED_STATUS",
                "operating_mode": self.operating_mode.value,
                "provenance_badge": self.provenance_badge,
                "connection_status": self.connection_status,
                "error": self.last_error
            })
            return {
                "success": False,
                "status": "DISCONNECTED",
                "error": self.last_error
            }

        # Step 3: Retrieve match metadata
        match_info = await adapter.fetch_match_details(match_id)
        if not match_info:
            raise ValueError(f"Match metadata not found for match_id: {match_id}")

        # Step 4: Retrieve current scorecard
        scorecard = await adapter.fetch_scorecard(match_id)

        # Step 5: Retrieve available ball-by-ball history
        ball_history = await adapter.fetch_ball_by_ball(match_id, since_seq=0)

        # Step 6: Initialise the correct match state
        target_score = getattr(match_info, "target_score", 0) or 0
        state_mgr = MatchStateManager(
            match_id=match_id,
            format=match_info.format,
            team1=match_info.team1,
            team2=match_info.team2,
            venue=match_info.venue,
            target=target_score
        )

        if ball_history:
            # Replay historical balls through state manager to establish exact crease state
            for d in ball_history:
                state_mgr.process_delivery(
                    batter=d.batter,
                    bowler=d.bowler,
                    runs_batter=d.runs_batter,
                    extra_runs=d.runs_extras,
                    extra_type=d.extra_type,
                    is_wicket=d.is_wicket,
                    wicket_kind=d.wicket_kind,
                    dismissed_player=d.dismissed_player,
                    non_striker=d.non_striker,
                    batter_hand=d.batter_hand,
                    bowler_type=d.bowler_type,
                    speed_kmh=d.speed_kmh
                )
        elif scorecard:
            # Scorecard-only tier: update match state aggregates without fabricating deliveries
            if isinstance(scorecard, dict):
                totals = scorecard.get("totals", {}) or (scorecard.get("score", [{}])[0] if isinstance(scorecard.get("score"), list) and scorecard.get("score") else {})
                state_mgr.current_score = int(totals.get("R", totals.get("r", 0)) or 0)
                state_mgr.wickets = int(totals.get("W", totals.get("w", 0)) or 0)
                overs_flt = float(totals.get("O", totals.get("o", 0.0)) or 0.0)
                state_mgr.over = int(overs_flt)
                state_mgr.ball = int(round((overs_flt - int(overs_flt)) * 10))
                state_mgr.legal_balls = state_mgr.over * 6 + state_mgr.ball

        # Extract real batting lineup from provider scorecard if available
        extracted_lineup: List[str] = []
        if isinstance(scorecard, dict):
            sc_list = scorecard.get("scorecard", [])
            if isinstance(sc_list, list) and sc_list:
                last_inn = sc_list[-1]
                for b_row in last_inn.get("batting", []):
                    b_info = b_row.get("batsman", b_row)
                    if isinstance(b_info, dict) and b_info.get("name"):
                        extracted_lineup.append(str(b_info["name"]))
        self.current_lineup = extracted_lineup if len(extracted_lineup) >= 2 else None

        # Step 7: Configure live feed engine
        self._session_seq += 1
        self.stop()
        if self.adapter:
            await self.adapter.close()
        self.adapter = adapter
        self.adapter_type = norm_provider
        self.operating_mode = OperatingMode.REAL_LIVE
        self.provenance_badge = "RSS_SCORE_ONLY" if norm_provider == "PUBLIC_RSS" else "LIVE"
        self.current_match_id = match_id
        self.current_venue = match_info.venue
        self.current_format = match_info.format
        self.current_team1 = match_info.team1
        self.current_team2 = match_info.team2
        self.win_prob_history = [50.0]
        self.last_win_prob = 0.5
        self.event_counter = 0
        self.last_delivery = None
        match_accumulator.reset({
            "match_id": match_id,
            "format": match_info.format,
            "venue": match_info.venue,
            "team1": match_info.team1,
            "team2": match_info.team2,
            "series": match_info.series_name,
            "adapter_type": norm_provider,
        })
        try:
            asyncio.create_task(asyncio.to_thread(analyst_feed.fetch_public_rss_posts, 4.0, False))
        except Exception:
            pass
        self.connection_status = "CONNECTED"
        self.last_error = None
        self.state_mgr = state_mgr
        setattr(adapter, "active_match_id", match_id)

        # Start live background consumer
        self.start()

        # Step 8: Broadcast new connection event and snapshot to WebSocket clients
        connection_packet = {
            "type": "MATCH_CONNECTED",
            "operating_mode": self.operating_mode.value,
            "provenance_badge": self.provenance_badge,
            "provider": norm_provider,
            "match_id": match_id,
            "match_info": {
                "format": match_info.format,
                "team1": match_info.team1,
                "team2": match_info.team2,
                "venue": match_info.venue,
                "series": match_info.series_name,
                "status": match_info.match_status
            },
            "state": {
                "score": state_mgr.current_score,
                "wickets": state_mgr.wickets,
                "over": state_mgr.over,
                "ball": state_mgr.ball,
                "crr": state_mgr.get_crr(),
                "rrr": state_mgr.get_rrr(),
                "striker": state_mgr.striker,
                "non_striker": state_mgr.non_striker,
                "bowler": state_mgr.current_bowler
            },
            "telemetry_mode": "BALL_BY_BALL" if ball_history else "SCORECARD_ONLY",
            "history_balls_ingested": len(ball_history),
            "timestamp": time.time()
        }
        await self.broadcast(connection_packet)

        return {
            "success": True,
            "status": "CONNECTED",
            "operating_mode": self.operating_mode.value,
            "provenance_badge": self.provenance_badge,
            "match_info": connection_packet["match_info"],
            "state": connection_packet["state"],
            "telemetry_mode": connection_packet["telemetry_mode"],
            "history_balls_ingested": len(ball_history)
        }

    async def _dispatch_webhooks(self, alerts: List[Dict[str, Any]], delivery: Dict[str, Any]) -> None:
        """Dispatches async signed JSON payloads to matching registered webhooks and records receipts."""
        secret = os.getenv("PITCHIQ_WEBHOOK_SECRET", "").encode("utf-8")
        async with httpx.AsyncClient(
            timeout=3.0, follow_redirects=False, transport=self._webhook_transport
        ) as client:
            for hook in list(self.webhooks):
                allowed_events = set(hook.get("events", []))
                min_swing = float(hook.get("min_wpa_swing_pts", 5.0))
                matched = [
                    a for a in alerts
                    if a["event"] in allowed_events
                    and (a["event"] != "WIN_PROB_SWING" or abs(float(a.get("wpa_pts", 0.0))) >= min_swing)
                ]
                if not matched:
                    continue
                try:
                    canonical_url, pinned_url, host_hdr, req_extensions = build_pinned_webhook_target(hook["url"])
                except ValueError as exc:
                    runtime_store.record_webhook_delivery(
                        hook["webhook_id"], matched[0]["event"], None, False, f"SSRF blocked: {exc}"[:160]
                    )
                    continue
                payload = json.dumps({
                    "match_id": delivery.get("match_id"),
                    "alerts": matched,
                    "score": f"{delivery.get('current_score', 0)}/{delivery.get('wickets', 0)}",
                    "over_ball": f"{delivery.get('over', 0)}.{delivery.get('ball', 1)}",
                    "timestamp": time.time(),
                }).encode("utf-8")
                headers = {"Content-Type": "application/json", "X-PitchIQ-Event": matched[0]["event"]}
                if secret:
                    sig = hmac.new(secret, payload, hashlib.sha256).hexdigest()
                    headers["X-PitchIQ-Signature"] = f"sha256={sig}"
                # Real outbound requests connect directly to the validated IP (Host + SNI)
                # to eliminate DNS TOCTOU windows; MockTransport tests receive canonical_url.
                post_url = canonical_url if self._webhook_transport is not None else pinned_url
                if self._webhook_transport is None and host_hdr:
                    headers["Host"] = host_hdr
                post_extensions = req_extensions if self._webhook_transport is None else {}
                try:
                    resp = await client.post(
                        post_url,
                        content=payload,
                        headers=headers,
                        extensions=post_extensions or None,
                    )
                    runtime_store.record_webhook_delivery(
                        hook["webhook_id"], matched[0]["event"], resp.status_code, 200 <= resp.status_code < 300
                    )
                except Exception as exc:
                    runtime_store.record_webhook_delivery(
                        hook["webhook_id"], matched[0]["event"], None, False, str(exc)[:160]
                    )

    async def _async_commentary_broadcast(self, deliv_dict: Dict[str, Any], sim_res: Dict[str, Any]):
        """Non-blocking background worker to generate and broadcast AI TV commentary."""
        try:
            ai_commentary = await asyncio.to_thread(ai_copilot.generate_ball_commentary, deliv_dict, sim_res)
            ai_advice = await asyncio.to_thread(ai_copilot.get_tactical_copilot_advice, deliv_dict)
            await self.broadcast({
                "type": "AI_COMMENTARY_UPDATE",
                "match_id": deliv_dict.get("match_id"),
                "ball_seq": deliv_dict.get("ball_seq"),
                "ai_commentary": ai_commentary,
                "ai_advice": ai_advice
            })
        except Exception:
            pass

    async def process_delivery(self, delivery: CanonicalDelivery, expected_session: Optional[int] = None) -> Dict[str, Any]:
        """
        Executes the sub-second prediction and analytics pipeline:
        1. Formats game state with all 10 contextual features:
           Match format, Innings, Overs, Legal balls, Venue, Batter, Bowler, Target, Current score, Wickets
        2. LightGBM next-ball outcome probabilities
        3. Monte Carlo forward simulations (offloaded to threadpool)
        4. Trajectory physics (real radar telemetry if available, else explicitly UNAVAILABLE)
        5. ICC fielding analysis (theoretical model labeled honestly)
        6. Non-blocking AI TV commentary dispatch
        """
        if expected_session is not None and expected_session != self._session_seq:
            return {}
        t0 = time.time()
        deliv_dict = delivery.model_dump() if hasattr(delivery, "model_dump") else delivery.dict()

        # Genuine venue resolution without hardcoding
        venue_name = deliv_dict.get("venue") or self.current_venue or "Unknown Venue"
        match_format = getattr(delivery, "format", None) or self.current_format or "T20"

        legal_balls_val = getattr(delivery, "legal_balls", None)
        if legal_balls_val is None:
            legal_balls_val = delivery.over * 6 + delivery.ball

        situation = {
            "format": match_format,
            "innings": delivery.innings,
            "over": delivery.over,
            "ball": delivery.ball,
            "legal_balls": legal_balls_val,
            "current_score": delivery.current_score,
            "wickets": delivery.wickets,
            "balls_remaining": delivery.balls_remaining,
            "crr": delivery.crr if hasattr(delivery, "crr") and delivery.crr > 0 else round((delivery.current_score * 6.0) / max(1, delivery.over * 6 + delivery.ball), 2),
            "target": delivery.target,
            "runs_needed": delivery.runs_needed,
            "rrr": delivery.rrr if hasattr(delivery, "rrr") and delivery.rrr > 0 else (round((delivery.runs_needed * 6.0) / max(1, delivery.balls_remaining), 2) if delivery.innings in [2, 4] and delivery.target > 0 else 0.0),
            "batter": delivery.batter,
            "non_striker": delivery.non_striker,
            "bowler": delivery.bowler,
            "batter_hand": delivery.batter_hand,
            "bowler_type": delivery.bowler_type,
            "venue": venue_name,
            "lineup": self.current_lineup,
        }

        # Record raw event if recording is active
        feed_recorder.record_raw(
            match_id=delivery.match_id,
            provider_id=self.adapter_type,
            raw_payload=deliv_dict,
            source_timestamp=deliv_dict.get("timestamp"),
            delivery=delivery,
        )

        # Parse commentary intelligence if commentary text exists
        comm_text = deliv_dict.get("commentary") or ""
        commentary_intel = commentary_parser.parse(comm_text)

        # Cross-check / idempotent arbitration tracking
        arb_result = cross_check_arbitrator.ingest_event(delivery, role="primary")

        # Offload CPU-heavy simulations off the asyncio event loop (<500ms budget before next ball)
        if str(match_format).upper() == "TEST":
            sim_res = await asyncio.to_thread(simulator.simulate_test_match, situation, n_sims=500)
            sim_res.setdefault("projected_score", sim_res.get("projected_innings_score", delivery.current_score))
        else:
            live_n_sims = 260 if int(delivery.balls_remaining or 0) > 140 else 500
            sim_res = await asyncio.to_thread(simulator.simulate_innings, situation, n_sims=live_n_sims)

        # LightGBM outcome prediction
        outcome_probs = simulator.get_ball_outcome_probs(situation)
        prob_labels = ["Dot", "1 Run", "2 Runs", "3 Runs", "4 Runs", "5 Runs", "6 Runs", "Wicket", "Extra"]
        probs_dict = {label: round(float(p), 4) for label, p in zip(prob_labels, outcome_probs)}

        # Compute WPA & plain-language explanation drivers
        curr_win_frac = float(sim_res.get("win_probability", 0.5))
        wpa = round(curr_win_frac - self.last_win_prob, 4)
        sim_res["wpa"] = wpa
        par_val = simulator.venue_par.get(venue_name, simulator.global_par)
        sim_res["drivers"] = simulator.explain_prediction_drivers(
            situation, outcome_probs, curr_win_frac, par_val, prev_win_prob=self.last_win_prob
        )
        self.last_win_prob = curr_win_frac

        # Honest 3D Ball tracking trajectory physics
        # Only simulate when genuine radar speed telemetry is present
        speed = delivery.speed_kmh
        btype = delivery.bowler_type or ""
        bhand = delivery.batter_hand or "RHB"
        if speed is not None and speed > 0:
            is_spin = "Spin" in btype
            pitch_y = commentary_intel.get("pitch_y_est_m") or (16.4 if is_spin else 15.3)
            traj = ball_tracker.simulate_delivery(
                speed_kmh=speed,
                pitch_y=pitch_y,
                swing_accel=0.4 if is_spin else 0.85,
                spin_turn_deg=2.4 if "Leg" in btype else (-2.6 if is_spin else 0.0)
            )
            traj["telemetry_source"] = "RADAR_TELEMETRY"
            traj["is_simulated"] = True
            traj["badge"] = "SIMULATED"
        elif commentary_intel.get("pitch_length") or commentary_intel.get("pitch_line"):
            traj = {
                "status": "FROM_COMMENTARY_CLUES",
                "length_label": commentary_intel.get("pitch_length") or "Unknown",
                "line_label": commentary_intel.get("pitch_line") or "Unknown",
                "telemetry_source": "FROM_COMMENTARY",
                "is_simulated": False,
                "badge": "FROM COMMENTARY",
            }
        else:
            # Honest labeling: Live radar speed was not provided by feed provider
            traj = {
                "status": "UNAVAILABLE",
                "message": "Live radar speed not provided in provider telemetry. Optical trajectory requires radar measurement.",
                "telemetry_source": None,
                "is_simulated": True,
                "badge": "UNAVAILABLE"
            }

        # Field setting analysis labeled as theoretical model based on ICC Playing Conditions
        field_state = field_optimizer.optimize_field(
            current_fielders=[],
            phase=delivery.phase,
            batter_hand=bhand,
            bowler_type=btype or "Right-arm Pace"
        )
        field_state["tracking_source"] = "THEORETICAL_MODEL"
        field_state["notice"] = "Tactical gap analysis derived from ICC restriction laws. Optical player coordinates unavailable."

        pipeline_latency_ms = round((time.time() - t0) * 1000, 1)
        self.latency_samples.append(pipeline_latency_ms)
        if len(self.latency_samples) > 200:
            self.latency_samples.pop(0)

        win_p = round(curr_win_frac * 100, 1)
        self.win_prob_history.append(win_p)
        if len(self.win_prob_history) > 60:
            self.win_prob_history.pop(0)

        now_ts = time.time()
        self.event_counter += 1
        self.last_event_timestamp = now_ts
        self.last_delivery = deliv_dict

        # Evaluate alert triggers (Wicket / >=5pt WPA swing)
        alerts_triggered = []
        if delivery.is_wicket:
            alerts_triggered.append({"event": "WICKET", "player": delivery.dismissed_player or delivery.batter, "timestamp": now_ts})
        if abs(wpa) >= 0.05:
            alerts_triggered.append({"event": "WIN_PROB_SWING", "wpa_pts": round(wpa * 100.0, 1), "timestamp": now_ts})
        if alerts_triggered:
            self.alert_history.extend(alerts_triggered)
            self.alert_history = self.alert_history[-100:]
            if self.webhooks:
                asyncio.create_task(self._dispatch_webhooks(alerts_triggered, deliv_dict))

        # Persist live/manual deliveries into DuckDB asynchronously (skip REPLAY so historical reads never write-lock)
        if self.operating_mode != OperatingMode.HISTORICAL_REPLAY:
            async def _persist_delivery():
                try:
                    await asyncio.to_thread(db_manager.insert_delivery, delivery)
                except Exception:
                    pass
            asyncio.create_task(_persist_delivery())

        # Dispatch non-blocking AI commentary task only when WebSocket UI clients are actively connected
        if self.active_connections:
            asyncio.create_task(self._async_commentary_broadcast(deliv_dict, sim_res))

        service_tier = cross_check_arbitrator.compute_service_tier(
            has_ball_by_ball=True,
            has_radar_speed=bool(speed is not None and speed > 0),
            has_live_field=False,
            last_update_age_s=0.0,
            connection_status=self.connection_status,
        ).value

        packet = {
            "type": "LIVE_DELIVERY",
            "operating_mode": self.operating_mode.value,
            "provenance_badge": self.provenance_badge,
            "adapter_type": self.adapter_type,
            "service_tier": service_tier,
            "model_version": "0.2.0",
            "match_id": delivery.match_id,
            "delivery": deliv_dict,
            "commentary_intel": commentary_intel,
            "arbitration": arb_result,
            "simulation": sim_res,
            "next_ball_probabilities": probs_dict,
            "ball_tracking": traj,
            "field_analysis": field_state,
            "alerts_triggered": alerts_triggered,
            "pipeline_latency_ms": pipeline_latency_ms,
            "timestamp": now_ts,
            "win_prob_history": self.win_prob_history
        }

        if expected_session is not None and expected_session != self._session_seq:
            return {}
        enriched_packet = match_accumulator.record_frame(packet)
        await self.broadcast(enriched_packet)
        return enriched_packet

    async def resync_manual_deliveries(self, deliveries: List[CanonicalDelivery]) -> None:
        """Rebuilds MANUAL timeline and state after undo, edit, or match load corrections."""
        self.win_prob_history = [50.0]
        self.last_win_prob = 0.5
        frames: List[Dict[str, Any]] = []
        for deliv in deliveries:
            d_dict = deliv.model_dump() if hasattr(deliv, "model_dump") else deliv.dict()
            legal_balls_val = deliv.over * 6 + deliv.ball
            situation = {
                "format": deliv.format or self.current_format or "T20",
                "innings": deliv.innings,
                "over": deliv.over,
                "ball": deliv.ball,
                "legal_balls": legal_balls_val,
                "current_score": deliv.current_score,
                "wickets": deliv.wickets,
                "balls_remaining": deliv.balls_remaining,
                "crr": deliv.crr,
                "target": deliv.target,
                "runs_needed": deliv.runs_needed,
                "rrr": deliv.rrr,
                "batter": deliv.batter,
                "non_striker": deliv.non_striker,
                "bowler": deliv.bowler,
                "batter_hand": deliv.batter_hand or "RHB",
                "bowler_type": deliv.bowler_type or "Right-arm Pace",
                "venue": self.manual_scorer.venue,
            }
            if str(situation["format"]).upper() == "TEST":
                sim_res = await asyncio.to_thread(simulator.simulate_test_match, situation, n_sims=250)
            else:
                sim_res = await asyncio.to_thread(simulator.simulate_innings, situation, n_sims=250)
            curr_wp = float(sim_res.get("win_probability", 0.5))
            sim_res["wpa"] = round(curr_wp - self.last_win_prob, 4)
            self.last_win_prob = curr_wp
            self.win_prob_history.append(round(curr_wp * 100.0, 1))
            frames.append({
                "type": "LIVE_DELIVERY",
                "operating_mode": OperatingMode.MANUAL_LIVE.value,
                "provenance_badge": "MANUAL",
                "adapter_type": "MANUAL",
                "match_id": deliv.match_id,
                "delivery": d_dict,
                "simulation": sim_res,
                "timestamp": d_dict.get("timestamp", time.time()),
                "win_prob_history": list(self.win_prob_history[-60:]),
            })
        match_accumulator.replace_mode_frames("MANUAL", frames)
        if deliveries:
            self.last_delivery = frames[-1]["delivery"]
        else:
            self.last_delivery = None

    async def _run_loop(self):
        """
        Asynchronous consumer loop for active adapter stream with automatic recovery.
        Exits immediately if the session sequence changes (e.g., adapter switched).
        """
        self.is_running = True
        loop_session = self._session_seq
        consecutive_failures = 0
        max_retries = 5

        while self.is_running and loop_session == self._session_seq and consecutive_failures < max_retries:
            try:
                if not self.adapter.is_connected:
                    ok = await self.adapter.connect()
                    if not ok:
                        self.connection_status = "DISCONNECTED"
                        self.last_error = getattr(self.adapter, "last_error", "Failed to connect to feed adapter")
                        consecutive_failures += 1
                        await asyncio.sleep(min(2 ** consecutive_failures, 10))
                        continue

                self.connection_status = "STREAMING"
                consecutive_failures = 0
                async for delivery in self.adapter.stream():
                    if not self.is_running or loop_session != self._session_seq:
                        break
                    if delivery is not None:
                        await self.process_delivery(delivery, expected_session=loop_session)

                if not self.is_running or loop_session != self._session_seq:
                    break
                await asyncio.sleep(2.0)

            except asyncio.CancelledError:
                self.is_running = False
                break
            except Exception as e:
                consecutive_failures += 1
                self.connection_status = "RECONNECTING" if consecutive_failures < max_retries else "ERROR"
                self.last_error = f"Stream error: {e}. Retrying ({consecutive_failures}/{max_retries})..."
                await self.broadcast({
                    "type": "FEED_STATUS",
                    "operating_mode": self.operating_mode.value,
                    "provenance_badge": self.provenance_badge,
                    "connection_status": self.connection_status,
                    "error": self.last_error
                })
                if consecutive_failures >= max_retries:
                    self.connection_status = "ERROR"
                    self.is_running = False
                    break
                await asyncio.sleep(min(2 ** consecutive_failures, 10))

    def start(self):
        self.is_running = True
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._run_loop())

    def stop(self):
        self.is_running = False
        if self.task and not self.task.done():
            self.task.cancel()
        self.task = None

    def get_latency_stats(self) -> Dict[str, float]:
        """Calculates p50 and p95 latency figures in milliseconds."""
        if not self.latency_samples:
            return {"p50": 0.0, "p95": 0.0, "samples": 0}
        arr = np.array(self.latency_samples)
        return {
            "p50": round(float(np.percentile(arr, 50)), 1),
            "p95": round(float(np.percentile(arr, 95)), 1),
            "samples": len(self.latency_samples)
        }

    def get_current_snapshot(self) -> Dict[str, Any]:
        now_ts = time.time()
        age_s = round(now_ts - self.last_event_timestamp, 1) if self.last_event_timestamp else None
        is_stale = bool(
            self.operating_mode == OperatingMode.REAL_LIVE
            and age_s is not None
            and age_s > 30.0
        )
        return {
            "operating_mode": self.operating_mode.value,
            "provenance_badge": self.provenance_badge,
            "adapter_type": self.adapter_type,
            "connection_status": self.connection_status,
            "current_match_id": self.current_match_id,
            "current_format": self.current_format,
            "current_venue": self.current_venue,
            "team1": self.current_team1,
            "team2": self.current_team2,
            "timeline_count": len(match_accumulator.timeline),
            "latest_ball_seq": len(match_accumulator.timeline),
            "last_error": self.last_error,
            "is_running": self.is_running,
            "events_processed": self.event_counter,
            "last_update_age_s": age_s,
            "is_stale": is_stale,
            "model_version": "0.2.0",
            "uptime_seconds": round(now_ts - self.start_time, 1),
            "latency": self.get_latency_stats(),
            "latest_delivery": self.last_delivery,
            "win_prob_history": self.win_prob_history,
            "analyst_signals": analyst_feed.summarize(match_keywords=[k for k in (self.current_team1, self.current_team2, self.current_venue) if k], limit=8),
        }


# Global live feed manager
live_feed = LiveFeedManager()
