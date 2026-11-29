"""
PitchIQ FastAPI Server
Provides high-performance REST APIs and WebSocket endpoints for live match analytics,
real-time ball tracking, field optimization, and natural language query.
"""

import os
import json
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from pitchiq.engine.simulator import simulator
from pitchiq.engine.ball_tracking import ball_tracker
from pitchiq.engine.field_optimizer import field_optimizer
from pitchiq.engine.nl_query import query_engine
from pitchiq.engine.replay_engine import replay_engine
from pitchiq.engine.live_feed import live_feed

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "static")
SAVED_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "saved")
REPORT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports", "evaluation_report.json")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load initial match and start autonomous live feed
    live_feed.load_match()
    live_feed.start(interval=2.5)
    yield
    # Shutdown: Stop live feed
    live_feed.stop()

app = FastAPI(
    title="PitchIQ Cricket Analytics API",
    description="Professional Zero-Licence-Cost Cricket Analytics Platform",
    version="1.0.0",
    lifespan=lifespan
)

# Mount static files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Request Models
class MatchLoadRequest(BaseModel):
    match_id: str

class LiveControlRequest(BaseModel):
    interval: Optional[float] = 2.5
    match_id: Optional[str] = None

class PredictBallRequest(BaseModel):
    innings: int = 1
    over: int = 0
    ball: int = 1
    current_score: int = 0
    wickets: int = 0
    balls_remaining: int = 120
    crr: float = 0.0
    target: int = 0
    runs_needed: int = 0
    rrr: float = 0.0
    batter_hand: str = "RHB"
    bowler_type: str = "Pace"
    venue: str = "Wankhede Stadium"

class TrackingRequest(BaseModel):
    speed_kmh: float = 138.0
    release_x: float = 0.35
    release_z: float = 2.10
    release_angle_vert: float = -4.5
    release_angle_horiz: float = -1.2
    pitch_y: float = 15.2
    swing_accel: float = 0.8
    spin_turn_deg: float = 0.0
    batter_impact_y: float = 18.8

class NLQueryRequest(BaseModel):
    query: str

class SQLQueryRequest(BaseModel):
    sql: str

class MatchupRequest(BaseModel):
    batter: str
    bowler: str

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>PitchIQ Backend Running</h1><p>Frontend static files not found.</p>"

# WebSocket Real-Time Live Feed Endpoint
@app.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    await live_feed.connect(websocket)
    try:
        while True:
            # Keep alive and listen for client messages (e.g. speed changes or match selection)
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                cmd = msg.get("command")
                if cmd == "SET_INTERVAL":
                    live_feed.interval_seconds = float(msg.get("interval", 2.5))
                elif cmd == "LOAD_MATCH":
                    m_id = msg.get("match_id")
                    live_feed.load_match(m_id)
                elif cmd == "PAUSE":
                    live_feed.stop()
                elif cmd == "RESUME":
                    live_feed.start(live_feed.interval_seconds)
                elif cmd == "STEP":
                    await live_feed.step_once()
            except Exception:
                pass
    except WebSocketDisconnect:
        live_feed.disconnect(websocket)

# Live Feed REST Controls
@app.get("/api/live/status")
async def get_live_status():
    return {
        "status": "RUNNING" if live_feed.is_running else "PAUSED",
        "active_clients": len(live_feed.active_connections),
        "interval_seconds": live_feed.interval_seconds,
        "match_id": live_feed.current_match_id,
        "match_info": live_feed.match_info,
        "ball_index": live_feed.current_ball_idx,
        "total_balls": len(live_feed.deliveries)
    }

@app.post("/api/live/start")
async def start_live_feed(req: LiveControlRequest):
    if req.match_id:
        live_feed.load_match(req.match_id)
    live_feed.start(interval=req.interval or 2.5)
    return {"success": True, "status": "STARTED", "interval": live_feed.interval_seconds}

@app.post("/api/live/stop")
async def stop_live_feed():
    live_feed.stop()
    return {"success": True, "status": "STOPPED"}

@app.post("/api/live/step")
async def step_live_feed():
    event = await live_feed.step_once()
    return {"success": True, "event": event}

# Standard REST Endpoints
@app.get("/api/matches")
async def list_matches(limit: int = 25):
    return {"matches": replay_engine.get_available_matches(limit=limit)}

@app.post("/api/match/load")
async def load_match(req: MatchLoadRequest):
    ok = live_feed.load_match(req.match_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Match not found")
    return {
        "success": True,
        "match_id": req.match_id,
        "info": live_feed.match_info,
        "total_deliveries": len(live_feed.deliveries)
    }

@app.post("/api/match/next_ball")
async def next_ball():
    state = await live_feed.step_once()
    if not state:
        return {"finished": True}
    return state

@app.post("/api/match/reset")
async def reset_match():
    live_feed.current_ball_idx = 0
    live_feed.win_prob_history = [50.0]
    return {"success": True}

@app.post("/api/predict/ball")
async def predict_ball(req: PredictBallRequest):
    state = req.dict()
    probs = simulator.get_ball_outcome_probs(state)
    sim_res = simulator.simulate_innings(state, n_sims=5000)
    labels = ["Dot", "1 Run", "2 Runs", "3 Runs", "4 Runs", "5 Runs", "6 Runs", "Wicket", "Extra"]
    return {
        "probabilities": {label: round(float(p), 4) for label, p in zip(labels, probs)},
        "simulation": sim_res
    }

@app.post("/api/tracking/simulate")
async def simulate_tracking(req: TrackingRequest):
    traj = ball_tracker.simulate_delivery(
        speed_kmh=req.speed_kmh,
        release_x=req.release_x,
        release_z=req.release_z,
        release_angle_vert=req.release_angle_vert,
        release_angle_horiz=req.release_angle_horiz,
        pitch_y=req.pitch_y,
        swing_accel=req.swing_accel,
        spin_turn_deg=req.spin_turn_deg,
        batter_impact_y=req.batter_impact_y
    )
    return traj

@app.post("/api/query/nl")
async def query_natural_language(req: NLQueryRequest):
    sql = query_engine.natural_language_to_sql(req.query)
    res = query_engine.execute_safe_sql(sql)
    res["generated_sql"] = sql
    return res

@app.post("/api/query/sql")
async def query_sql(req: SQLQueryRequest):
    return query_engine.execute_safe_sql(req.sql)

@app.post("/api/matchup")
async def get_matchup(req: MatchupRequest):
    matchups_file = os.path.join(SAVED_DIR, "matchups.json")
    if not os.path.exists(matchups_file):
        raise HTTPException(status_code=404, detail="Matchup records not found")
    with open(matchups_file, "r") as f:
        data = json.load(f)
    key = f"{req.batter}__vs__{req.bowler}"
    if key in data:
        return {"found": True, "matchup": data[key]}
    
    b_sub = req.batter.lower()
    bw_sub = req.bowler.lower()
    for k, v in data.items():
        if b_sub in v["batter"].lower() and bw_sub in v["bowler"].lower():
            return {"found": True, "matchup": v}

    return {
        "found": False,
        "message": f"No direct head-to-head balls recorded between {req.batter} and {req.bowler}."
    }

@app.get("/api/evaluation")
async def get_evaluation_report():
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r") as f:
            return json.load(f)
    return {"message": "Report not yet generated"}
