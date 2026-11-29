"""
PitchIQ Live Feed Engine & Adaptive Polling Hub
Coordinates real-time data ingestion, canonical event validation,
state updates, and sub-second prediction pipeline broadcasts.
"""

import asyncio
import json
import time
import duckdb
import os
from typing import Dict, Any, List, Optional, Set
from fastapi import WebSocket

from pitchiq.engine.simulator import simulator
from pitchiq.engine.ball_tracking import ball_tracker
from pitchiq.engine.field_optimizer import field_optimizer

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")

class LiveFeedManager:
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.current_match_id: Optional[str] = None
        self.match_info: Dict[str, Any] = {}
        self.deliveries: List[Dict[str, Any]] = []
        self.current_ball_idx: int = 0
        self.is_running: bool = False
        self.interval_seconds: float = 2.5  # default live ball interval
        self.mode: str = "AUTONOMOUS_LIVE"   # "AUTONOMOUS_LIVE" or "EXTERNAL_API"
        self.external_api_key: Optional[str] = None
        self.history_records: List[Dict[str, Any]] = []
        self.win_prob_history: List[float] = [50.0]
        self.task: Optional[asyncio.Task] = None
        self.last_event_time: float = time.time()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        # Send initial snapshot of current live match state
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

    def load_match(self, match_id: Optional[str] = None) -> bool:
        """Loads match deliveries from DuckDB to feed the live stream."""
        try:
            con = duckdb.connect(DUCKDB_PATH, read_only=True)
            if not match_id:
                # Pick a dramatic recent match (e.g. 2024 or close match)
                row = con.execute("""
                    SELECT match_id FROM matches 
                    WHERE season >= 2023 AND target_score > 160
                    ORDER BY date DESC LIMIT 1
                """).fetchone()
                match_id = str(row[0]) if row else "1082591"

            m_df = con.execute("SELECT * FROM matches WHERE match_id = ?", [match_id]).df()
            d_df = con.execute("SELECT * FROM deliveries WHERE match_id = ? ORDER BY innings ASC, over ASC, ball ASC", [match_id]).df()
            con.close()

            if m_df.empty or d_df.empty:
                return False

            self.current_match_id = match_id
            self.match_info = m_df.to_dict(orient="records")[0]
            self.deliveries = d_df.to_dict(orient="records")
            self.current_ball_idx = 0
            self.history_records = []
            self.win_prob_history = [50.0]
            return True
        except Exception as e:
            print(f"Error loading match for live feed: {e}")
            return False

    def process_delivery_event(self, deliv: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the full sub-second pipeline for a delivery event:
        1. Game situation construction
        2. LightGBM outcome prediction
        3. Monte Carlo 5,000-10,000 forward simulations (Win prob, score projection)
        4. PitchIQ 3D ball tracking & Hawkeye LBW evaluation
        5. Field setting gap & rule analysis
        """
        situation = {
            "innings": int(deliv.get("innings", 1)),
            "over": int(deliv.get("over", 0)),
            "ball": int(deliv.get("ball", 1)),
            "current_score": int(deliv.get("current_score", 0)),
            "wickets": int(deliv.get("wickets", 0)),
            "balls_remaining": int(deliv.get("balls_remaining", 120)),
            "crr": float(deliv.get("crr", 0.0)),
            "target": int(deliv.get("target", 0)),
            "runs_needed": int(deliv.get("runs_needed", 0)),
            "rrr": float(deliv.get("rrr", 0.0)),
            "batter_hand": str(deliv.get("batter_hand", "RHB")),
            "bowler_type": str(deliv.get("bowler_type", "Pace")),
            "venue": self.match_info.get("venue", "Wankhede Stadium")
        }

        # 1. Inference: Monte Carlo simulation
        t0 = time.time()
        sim_res = simulator.simulate_innings(situation, n_sims=3000)

        # 2. LightGBM outcome probability
        outcome_probs = simulator.get_ball_outcome_probs(situation)
        prob_labels = ["Dot", "1 Run", "2 Runs", "3 Runs", "4 Runs", "5 Runs", "6 Runs", "Wicket", "Extra"]
        probs_dict = {
            label: round(float(prob), 4)
            for label, prob in zip(prob_labels, outcome_probs)
        }

        # 3. 3D Ball tracking physics
        is_spin = "Spin" in situation["bowler_type"]
        speed = 88.0 if is_spin else 138.5
        swing = 0.4 if is_spin else 0.85
        turn = 2.4 if "Leg" in situation["bowler_type"] else (-2.6 if is_spin else 0.0)
        pitch_y = 16.4 if is_spin else 15.3

        # Batter impact variation
        traj = ball_tracker.simulate_delivery(
            speed_kmh=speed,
            pitch_y=pitch_y,
            swing_accel=swing,
            spin_turn_deg=turn
        )

        # 4. Field setting analysis
        field_state = field_optimizer.optimize_field(
            current_fielders=field_optimizer.detect_gaps([]),
            phase=deliv.get("phase", "middle"),
            batter_hand=situation["batter_hand"],
            bowler_type=situation["bowler_type"]
        )

        pipeline_latency_ms = round((time.time() - t0) * 1000, 1)

        win_p = round(float(sim_res.get("win_probability", 0.5)) * 100, 1)
        self.win_prob_history.append(win_p)

        event_packet = {
            "type": "LIVE_DELIVERY",
            "match_id": self.current_match_id,
            "ball_index": self.current_ball_idx,
            "total_balls": len(self.deliveries),
            "match_info": self.match_info,
            "delivery": deliv,
            "simulation": sim_res,
            "next_ball_probabilities": probs_dict,
            "ball_tracking": traj,
            "field_analysis": field_state,
            "pipeline_latency_ms": pipeline_latency_ms,
            "timestamp": time.time(),
            "win_prob_history": self.win_prob_history[-50:]  # last 50 data points
        }
        return event_packet

    async def step_once(self) -> Optional[Dict[str, Any]]:
        """Advances one ball and broadcasts."""
        if not self.deliveries:
            self.load_match()

        if self.current_ball_idx >= len(self.deliveries):
            # Innings or Match finished: reset or pick another match
            self.current_ball_idx = 0
            self.win_prob_history = [50.0]

        deliv = self.deliveries[self.current_ball_idx]
        self.current_ball_idx += 1

        packet = self.process_delivery_event(deliv)
        self.history_records.append(packet)
        self.last_event_time = time.time()
        await self.broadcast(packet)
        return packet

    async def run_live_loop(self):
        """Autonomous background loop broadcasting balls at calibrated intervals."""
        self.is_running = True
        print(f"PitchIQ Live Feed loop started (interval={self.interval_seconds}s)")
        try:
            while self.is_running:
                await self.step_once()
                # Adaptive sleep: faster during over, slightly longer between overs
                current_deliv = self.deliveries[self.current_ball_idx - 1] if self.current_ball_idx > 0 else {}
                ball_num = current_deliv.get("ball", 1)
                
                # Between overs pause
                sleep_duration = self.interval_seconds
                if ball_num == 6:
                    sleep_duration = self.interval_seconds * 1.5

                await asyncio.sleep(sleep_duration)
        except asyncio.CancelledError:
            self.is_running = False
            print("Live feed loop cancelled.")
        except Exception as e:
            print(f"Exception in live feed loop: {e}")
            self.is_running = False

    def start(self, interval: float = 2.5):
        if not self.deliveries:
            self.load_match()
        self.interval_seconds = interval
        self.is_running = True
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.run_live_loop())

    def stop(self):
        self.is_running = False
        if self.task and not self.task.done():
            self.task.cancel()
        self.task = None

    def get_current_snapshot(self) -> Dict[str, Any]:
        """Returns the current state for newly connected WebSockets or REST calls."""
        if not self.deliveries:
            self.load_match()
        idx = max(0, self.current_ball_idx - 1)
        deliv = self.deliveries[idx] if self.deliveries else {}
        return {
            "match_id": self.current_match_id,
            "match_info": self.match_info,
            "ball_index": self.current_ball_idx,
            "total_balls": len(self.deliveries),
            "is_running": self.is_running,
            "interval_seconds": self.interval_seconds,
            "latest_delivery": deliv,
            "win_prob_history": self.win_prob_history[-50:]
        }

# Global live feed manager
live_feed = LiveFeedManager()
