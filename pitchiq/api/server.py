"""
PitchIQ FastAPI Server
Provides high-performance REST APIs, WebSocket endpoints (/ws/live),
live health/metrics monitoring, manual scorer endpoints, and natural language query.
"""

import os
import json
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

from pitchiq.engine.simulator import simulator
from pitchiq.engine.ball_tracking import ball_tracker
from pitchiq.engine.field_optimizer import field_optimizer
from pitchiq.engine.nl_query import query_engine
from pitchiq.engine.replay_engine import replay_engine
from pitchiq.engine.research_engine import research_engine
from pitchiq.engine.live_feed import live_feed
from pitchiq.engine.live_discovery import live_scanner
from pitchiq.engine.adapters import adapter_registry, ReplayAdapter, ManualScorerAdapter
from pitchiq.models.continuous_learner import continuous_learner
from pitchiq.data.schema import CanonicalDelivery
from pitchiq.engine.ai_copilot import ai_copilot

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "static")
SAVED_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "saved")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_PATH = os.path.join(REPO_ROOT, "reports", "evaluation_report.json")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: connect active adapter and start background loop
    await live_feed.adapter.connect()
    live_feed.start()
    yield
    # Shutdown
    live_feed.stop()
    await live_feed.adapter.close()

app = FastAPI(
    title="PitchIQ Cricket Analytics API",
    description="Professional Open-Source Cricket Analytics Platform",
    version="0.1.0",
    lifespan=lifespan
)

# Mount static files
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Request Models
class ManualBallRequest(BaseModel):
    batter: str = "Striker"
    bowler: str = "Bowler"
    runs_batter: int = Field(0, ge=0, le=6)
    extra_runs: int = Field(0, ge=0, le=7)
    extra_type: Optional[str] = None # "wide", "noball", "bye", "legbye"
    is_wicket: bool = False
    wicket_kind: str = ""
    dismissed_player: str = ""
    batter_hand: str = "RHB"
    bowler_type: str = "Right-arm Pace"

class AdapterSwitchRequest(BaseModel):
    adapter_type: str  # "REPLAY", "MANUAL", "HTTP_POLL"
    match_id: Optional[str] = None
    speed: Optional[float] = 1.0
    url: Optional[str] = None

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
    params: Optional[List[Any]] = None

class MatchupRequest(BaseModel):
    batter: str
    bowler: str

class TopScorerRequest(BaseModel):
    batters: List[Dict[str, Any]]
    format: str = "T20"
    venue: str = "Wankhede Stadium"
    n_sims: int = 5000

class TestPredictRequest(BaseModel):
    day: int = 1
    session: int = 1
    innings: int = 1
    current_score: int = 100
    wickets: int = 2
    target: int = 0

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
    batter: str = ""
    bowler: str = ""
    batter_hand: str = "RHB"
    bowler_type: str = "Right-arm Pace"
    venue: str = "Wankhede Stadium"

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>PitchIQ Backend Running</h1><p>Static dashboard not found.</p>"

# Health & Metrics Monitoring Endpoints
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": "0.1.0",
        "uptime_seconds": round(time.time() - live_feed.start_time, 1),
        "adapter_active": live_feed.adapter_type
    }

@app.get("/metrics")
async def metrics():
    lat = live_feed.get_latency_stats()
    return {
        "latency_p50_ms": lat["p50"],
        "latency_p95_ms": lat["p95"],
        "latency_samples": lat["samples"],
        "active_websocket_connections": len(live_feed.active_connections),
        "events_processed_total": live_feed.event_counter
    }

# WebSocket Real-Time Endpoint
@app.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    await live_feed.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                cmd = msg.get("command")
                if cmd == "SET_SPEED":
                    speed = float(msg.get("speed", 1.0))
                    if isinstance(live_feed.adapter, ReplayAdapter):
                        live_feed.adapter.speed_multiplier = speed
                elif cmd == "PAUSE":
                    live_feed.stop()
                elif cmd == "RESUME":
                    live_feed.start()
            except Exception:
                pass
    except WebSocketDisconnect:
        live_feed.disconnect(websocket)

# Manual Live Scorer Endpoints
@app.post("/api/scorer/submit")
async def submit_manual_ball(req: ManualBallRequest):
    """Submits a delivery from the manual live scorer and pushes through prediction pipeline."""
    deliv = live_feed.manual_scorer.submit_ball(
        batter=req.batter,
        bowler=req.bowler,
        runs_batter=req.runs_batter,
        extra_runs=req.extra_runs,
        extra_type=req.extra_type,
        is_wicket=req.is_wicket,
        wicket_kind=req.wicket_kind,
        dismissed_player=req.dismissed_player,
        batter_hand=req.batter_hand,
        bowler_type=req.bowler_type
    )
    # Process immediately
    packet = await live_feed.process_delivery(deliv)
    return {"success": True, "delivery": deliv.dict(), "pipeline_packet": packet}

@app.post("/api/scorer/reset")
async def reset_manual_scorer(match_id: str = "LIVE_MATCH_01", target: int = 0):
    live_feed.manual_scorer = ManualScorerAdapter(match_id=match_id, target=target)
    if live_feed.adapter_type == "MANUAL":
        live_feed.adapter = live_feed.manual_scorer
    return {"success": True, "match_id": match_id, "target": target}

@app.post("/api/adapter/switch")
async def switch_adapter_endpoint(req: AdapterSwitchRequest):
    await live_feed.switch_adapter(
        adapter_type=req.adapter_type,
        match_id=req.match_id,
        speed=req.speed or 1.0,
        url=req.url
    )
    return {"success": True, "active_adapter": live_feed.adapter_type}

@app.get("/api/providers/status")
async def get_providers_status():
    """Returns connectivity and health status for all registered feed providers."""
    return {
        "providers": adapter_registry.get_status_report(),
        "active_adapter": live_feed.adapter_type
    }

@app.get("/api/live/matches")
async def get_live_matches(force_refresh: bool = False):
    """Discovers in-progress live cricket matches across T20, ODI, and Test directly via Provider Registry."""
    return await live_scanner.discover_live_matches_async(force_refresh=force_refresh)

@app.get("/api/demo/fixtures")
async def get_demo_fixtures():
    """Returns separate demonstration fixtures explicitly marked as SIMULATED."""
    return {
        "status": "success",
        "mode": "SIMULATED_DEMO",
        "matches": live_scanner.get_simulated_demo_fixtures()
    }

@app.get("/api/replay/fixtures")
async def get_replay_fixtures():
    """Returns historical matches available for replay from DuckDB store."""
    matches = await live_scanner.get_historical_replay_matches_async()
    return {
        "status": "success",
        "mode": "HISTORICAL_REPLAY",
        "matches": matches
    }

@app.get("/api/live/state")
async def get_live_state():
    """Returns current live match state snapshot."""
    return live_feed.get_current_snapshot()

@app.get("/api/matches")
async def list_matches(limit: int = 25):
    return {"matches": replay_engine.get_available_matches(limit=limit)}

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

@app.post("/api/predict/top-scorer")
async def predict_top_scorer(req: TopScorerRequest):
    """Predicts batter run distributions, P(top scorer), P(50+), and expected runs."""
    predictions = simulator.predict_top_scorer(
        batters=req.batters,
        format=req.format,
        venue=req.venue,
        n_sims=req.n_sims
    )
    return {
        "format": req.format,
        "venue": req.venue,
        "simulations": req.n_sims,
        "predictions": predictions
    }

@app.post("/api/predict/test-match")
async def predict_test_match(req: TestPredictRequest):
    """Simulates Test match session dynamics and estimates Win/Draw/Loss probabilities."""
    return simulator.simulate_test_match(req.model_dump())

@app.get("/api/models/card")
async def get_model_card():
    """Returns official model card with calibration metrics and architecture specs."""
    card_path = os.path.join(SAVED_DIR, "model_card.json")
    if os.path.exists(card_path):
        with open(card_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"message": "Model card not found."}

# Standard Analytical Query Endpoints
@app.post("/api/query/nl")
async def query_natural_language(req: NLQueryRequest):
    sql, params = query_engine.natural_language_to_sql(req.query)
    res = query_engine.execute_safe_sql(sql, params=params)
    res["generated_sql"] = sql
    return res

@app.post("/api/query/sql")
async def query_sql(req: SQLQueryRequest):
    return query_engine.execute_safe_sql(req.sql, params=req.params)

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

@app.post("/api/matchup")
async def get_matchup(req: MatchupRequest):
    """Returns Batter vs Bowler head-to-head records with Empirical Bayes shrinkage."""
    res = research_engine.get_empirical_bayes_matchup(req.batter, req.bowler)
    if res.get("found"):
        return {"found": True, "matchup": res}
    return {
        "found": False,
        "message": res.get("message", f"No direct head-to-head recorded between {req.batter} and {req.bowler}.")
    }

@app.get("/api/evaluation")
async def get_evaluation_report():
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r") as f:
            return json.load(f)
    return {"message": "Report not yet generated"}

# Historical Match Research Endpoints
@app.get("/api/research/filters")
async def get_research_filters():
    return research_engine.get_filter_options()

@app.get("/api/research/matches")
async def list_research_matches(
    season: Optional[int] = None,
    team: Optional[str] = None,
    venue: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 50,
    offset: int = 0
):
    return research_engine.list_matches(
        season=season,
        team=team,
        venue=venue,
        search=search,
        limit=limit,
        offset=offset
    )

@app.get("/api/research/match/{match_id}")
async def get_research_match_details(match_id: str):
    details = research_engine.get_match_details(match_id)
    if not details:
        raise HTTPException(status_code=404, detail="Match not found")
    return details

@app.get("/api/research/match/{match_id}/wagon-wheel")
async def get_research_wagon_wheel(match_id: str, innings: Optional[int] = None):
    """Returns 360-degree wagon wheel shot distribution for a historical match."""
    return research_engine.get_wagon_wheel_data(match_id=match_id, innings=innings)

@app.get("/api/research/match/{match_id}/pitch-map")
async def get_research_pitch_map(match_id: str, innings: Optional[int] = None):
    """Returns delivery landing lengths and lines for a historical match."""
    return research_engine.get_pitch_map_data(match_id=match_id, innings=innings)

@app.get("/api/research/match/{match_id}/worm")
async def get_research_worm(match_id: str):
    """Returns over-by-over cumulative worm timeline for a historical match."""
    details = research_engine.get_match_details(match_id)
    if not details:
        raise HTTPException(status_code=404, detail="Match not found")
    return {"match_id": match_id, "worm": details.get("worm", []), "phases": details.get("phases", [])}

# Live Match Global Discovery Endpoints
@app.get("/api/live/discover")
async def discover_live_matches(force_refresh: bool = False):
    """
    Returns currently discovered in-progress cricket matches worldwide across Test, ODI, T20.
    When API credentials are not configured, returns explicit UNCONFIGURED error.
    Never silently returns simulated matches as genuine live matches.
    """
    return await live_scanner.discover_live_matches_async(force_refresh=force_refresh)

class ConnectLiveMatchRequest(BaseModel):
    match_id: str
    provider_id: Optional[str] = None

@app.post("/api/live/connect")
async def connect_live_match(req: ConnectLiveMatchRequest):
    """
    Connects the live feed engine directly to a match using the genuine 8-step workflow:
    1. Select provider
    2. Establish connection to provider
    3. Retrieve match metadata
    4. Retrieve current scorecard
    5. Retrieve available ball-by-ball history
    6. Initialise the correct match state in MatchStateManager
    7. Start the provider's live update process
    8. Broadcast new events to WebSocket clients
    """
    provider = (req.provider_id or "").upper()
    if not provider:
        if req.match_id.startswith("cric_"):
            provider = "CRICDATA"
        elif req.match_id.startswith("cricbuzz_"):
            provider = "CRICBUZZ"
        elif req.match_id.startswith("DEMO_") or req.match_id.startswith("LIVE_"):
            provider = "SIMULATED"
        else:
            provider = "REPLAY"

    if provider in ["CRICDATA", "CRICBUZZ", "SPORTMONKS"]:
        try:
            res = await live_feed.connect_live_match(provider_id=provider, match_id=req.match_id)
            return res
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to connect to live match: {e}")
    elif provider in ["SIMULATED", "DEMO"]:
        m = live_scanner.get_match_by_id(req.match_id)
        if not m:
            raise HTTPException(status_code=404, detail="Demo match fixture not found")
        await live_feed.switch_adapter("SIMULATED_DEMO", match_id=req.match_id)
        return {
            "success": True,
            "status": "CONNECTED",
            "operating_mode": "SIMULATED_DEMO",
            "provenance_badge": "SIMULATED",
            "match": m
        }
    elif provider == "MANUAL":
        await live_feed.switch_adapter("MANUAL", match_id=req.match_id)
        return {
            "success": True,
            "status": "CONNECTED",
            "operating_mode": "MANUAL_LIVE",
            "provenance_badge": "MANUAL",
            "match_id": req.match_id
        }
    else: # REPLAY
        raw_match_id = req.match_id.replace("replay_", "")
        await live_feed.switch_adapter("REPLAY", match_id=raw_match_id)
        return {
            "success": True,
            "status": "CONNECTED",
            "operating_mode": "HISTORICAL_REPLAY",
            "provenance_badge": "REPLAY",
            "match_id": req.match_id
        }

# Autonomous Continuous Learning Endpoints
@app.post("/api/model/adapt")
async def trigger_model_adaptation():
    """Executes incremental daily model adaptation pipeline and hot-reloads booster in memory."""
    res = continuous_learner.run_daily_adaptation()
    simulator.load_model()
    return res

@app.get("/api/model/adaptation-history")
async def get_adaptation_history():
    """Returns continuous learning audit ledger, drift tracking, and booster health history."""
    return {
        "status": "success",
        "history": continuous_learner.get_adaptation_history()
    }

# AI Cricket Analyst Copilot Endpoints
class AIChatRequest(BaseModel):
    message: str
    match_state: Optional[Dict[str, Any]] = None

@app.post("/api/ai/chat")
async def chat_with_copilot(req: AIChatRequest):
    """Answers user tactical prompts with local Ollama Claude Code / Qwen model and analytical engine."""
    state = req.match_state or live_feed.last_delivery or {}
    advice = ai_copilot.get_tactical_copilot_advice(state, user_query=req.message)
    return advice

@app.get("/api/ai/status")
async def get_ai_status():
    """Returns local Ollama service status, active model, and available models."""
    return {
        "is_ollama_available": ai_copilot.is_ollama_available,
        "active_model": ai_copilot.active_model,
        "available_models": ai_copilot.available_models,
        "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    }

class MatchBriefRequest(BaseModel):
    match_details: Dict[str, Any]

@app.post("/api/ai/brief")
async def generate_match_brief(req: MatchBriefRequest):
    """Synthesizes executive tactical summary and match dossier for analysts."""
    return ai_copilot.synthesize_match_brief(req.match_details)
