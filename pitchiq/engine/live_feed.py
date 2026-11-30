"""
PitchIQ Live Feed Engine & Adaptive Polling Hub
Coordinates real-time data ingestion via pluggable FeedAdapters (Replay, ManualScorer, HttpPoll),
state updates, and sub-second prediction pipeline broadcasts over WebSockets.
"""

import asyncio
import time
import numpy as np
from typing import Dict, Any, List, Optional, Set
from fastapi import WebSocket

from pitchiq.data.schema import CanonicalDelivery
from pitchiq.data.database import db_manager
from pitchiq.engine.adapters import FeedAdapter, ReplayAdapter, ManualScorerAdapter, HttpPollAdapter
from pitchiq.engine.simulator import simulator
from pitchiq.engine.ball_tracking import ball_tracker
from pitchiq.engine.field_optimizer import field_optimizer
from pitchiq.engine.ai_copilot import ai_copilot

class LiveFeedManager:
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.adapter: FeedAdapter = ReplayAdapter(speed_multiplier=1.0)
        self.manual_scorer = ManualScorerAdapter()
        self.adapter_type: str = "REPLAY"  # "REPLAY", "MANUAL", "HTTP_POLL"
        self.is_running: bool = False
        self.interval_seconds: float = 2.5
        self.win_prob_history: List[float] = [50.0]
        self.latency_samples: List[float] = []
        self.last_delivery: Optional[Dict[str, Any]] = None
        self.task: Optional[asyncio.Task] = None
        self.event_counter: int = 0
        self.start_time: float = time.time()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        # Send initial snapshot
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
        """Switches the active data feed adapter."""
        if self.adapter:
            await self.adapter.close()

        if adapter_type == "MANUAL":
            self.adapter = self.manual_scorer
            self.adapter_type = "MANUAL"
        elif adapter_type == "HTTP_POLL":
            url = kwargs.get("url", "")
            self.adapter = HttpPollAdapter(endpoint_url=url)
            self.adapter_type = "HTTP_POLL"
        else:
            match_id = kwargs.get("match_id")
            speed = float(kwargs.get("speed", 1.0))
            self.adapter = ReplayAdapter(match_id=match_id, speed_multiplier=speed)
            self.adapter_type = "REPLAY"

        await self.adapter.connect()
        # Restart loop if already running
        if self.is_running:
            self.stop()
            self.start()

    async def process_delivery(self, delivery: CanonicalDelivery) -> Dict[str, Any]:
        """
        Executes the sub-second prediction pipeline:
        1. Formats game state
        2. LightGBM next-ball outcome probabilities
        3. Monte Carlo 5,000 forward simulations (offloaded to thread pool)
        4. 3D Ball tracking trajectory physics & LBW adjudication
        5. Field setting gap analysis
        """
        t0 = time.time()
        deliv_dict = delivery.dict()

        situation = {
            "innings": delivery.innings,
            "over": delivery.over,
            "ball": delivery.ball,
            "current_score": delivery.current_score,
            "wickets": delivery.wickets,
            "balls_remaining": delivery.balls_remaining,
            "crr": round((delivery.current_score / max(1.0, (120 - delivery.balls_remaining) / 6.0)), 2),
            "target": delivery.target,
            "runs_needed": delivery.runs_needed,
            "rrr": round((delivery.runs_needed / max(0.1, delivery.balls_remaining / 6.0)), 2) if delivery.innings == 2 else 0.0,
            "batter_hand": delivery.batter_hand,
            "bowler_type": delivery.bowler_type,
            "venue": "Wankhede Stadium"
        }

        # Offload CPU-heavy Monte Carlo simulations off the asyncio event loop
        sim_res = await asyncio.to_thread(simulator.simulate_innings, situation, n_sims=3000)

        # LightGBM outcome prediction
        outcome_probs = simulator.get_ball_outcome_probs(situation)
        prob_labels = ["Dot", "1 Run", "2 Runs", "3 Runs", "4 Runs", "5 Runs", "6 Runs", "Wicket", "Extra"]
        probs_dict = {label: round(float(p), 4) for label, p in zip(prob_labels, outcome_probs)}

        # 3D Ball tracking physics
        is_spin = "Spin" in delivery.bowler_type
        speed = 88.0 if is_spin else 138.5
        swing = 0.4 if is_spin else 0.85
        turn = 2.4 if "Leg" in delivery.bowler_type else (-2.6 if is_spin else 0.0)
        pitch_y = 16.4 if is_spin else 15.3

        traj = ball_tracker.simulate_delivery(
            speed_kmh=speed,
            pitch_y=pitch_y,
            swing_accel=swing,
            spin_turn_deg=turn
        )

        # Field setting analysis
        field_state = field_optimizer.optimize_field(
            current_fielders=field_optimizer.detect_gaps([]),
            phase=delivery.phase,
            batter_hand=delivery.batter_hand,
            bowler_type=delivery.bowler_type
        )

        pipeline_latency_ms = round((time.time() - t0) * 1000, 1)
        self.latency_samples.append(pipeline_latency_ms)
        if len(self.latency_samples) > 200:
            self.latency_samples.pop(0)

        win_p = round(float(sim_res.get("win_probability", 0.5)) * 100, 1)
        self.win_prob_history.append(win_p)
        if len(self.win_prob_history) > 60:
            self.win_prob_history.pop(0)

        self.event_counter += 1
        self.last_delivery = deliv_dict

        # Persist delivery into DuckDB repository with deduplication
        try:
            db_manager.insert_delivery(delivery)
        except Exception as e:
            print(f"Warning: DuckDB delivery insert failed: {e}")

        ai_commentary = ai_copilot.generate_ball_commentary(deliv_dict, sim_res)
        ai_advice = ai_copilot.get_tactical_copilot_advice(deliv_dict)

        packet = {
            "type": "LIVE_DELIVERY",
            "adapter_type": self.adapter_type,
            "match_id": delivery.match_id,
            "delivery": deliv_dict,
            "simulation": sim_res,
            "next_ball_probabilities": probs_dict,
            "ball_tracking": traj,
            "field_analysis": field_state,
            "ai_commentary": ai_commentary,
            "ai_advice": ai_advice,
            "pipeline_latency_ms": pipeline_latency_ms,
            "timestamp": time.time(),
            "win_prob_history": self.win_prob_history
        }

        await self.broadcast(packet)
        return packet

    async def _run_loop(self):
        """Asynchronous consumer loop for active adapter stream."""
        self.is_running = True
        try:
            if not self.adapter.is_connected:
                await self.adapter.connect()

            async for delivery in self.adapter.stream():
                if not self.is_running:
                    break
                await self.process_delivery(delivery)
        except asyncio.CancelledError:
            self.is_running = False
        except Exception as e:
            print(f"Exception in live feed loop: {e}")
            self.is_running = False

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
        return {
            "adapter_type": self.adapter_type,
            "is_running": self.is_running,
            "events_processed": self.event_counter,
            "uptime_seconds": round(time.time() - self.start_time, 1),
            "latency": self.get_latency_stats(),
            "latest_delivery": self.last_delivery,
            "win_prob_history": self.win_prob_history
        }

# Global live feed manager
live_feed = LiveFeedManager()
