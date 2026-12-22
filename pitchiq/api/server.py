"""
PitchIQ FastAPI Server
Provides high-performance REST APIs, WebSocket endpoints (/ws/live),
live health/metrics monitoring, manual scorer endpoints, and natural language query.
"""

import os
import hmac
import hashlib
import json
import time
import logging
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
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
from pitchiq.engine.commentary_parser import commentary_parser, parse_quick_delivery_command
from pitchiq.engine.arbitrator import cross_check_arbitrator
from pitchiq.engine.recorder import feed_recorder
from pitchiq.models.continuous_learner import continuous_learner
from pitchiq.data.schema import CanonicalDelivery
from pitchiq.engine.ai_copilot import ai_copilot
from pitchiq.engine.ai_provider import generate_text, get_provider_status, resolve_llm_config
from pitchiq.engine.match_selector import discover_all_sources
from pitchiq.engine.analyst_posts import analyst_feed
from pitchiq.engine.accumulator import match_accumulator
from pitchiq.engine.persistence import runtime_store
from pitchiq.engine.coach_report import (
    build_fan_pulse,
    generate_coach_report,
    generate_scouting_dossier,
    render_coach_report_html,
    render_coach_report_markdown,
    render_scouting_dossier_html,
    render_scouting_dossier_markdown,
)
from pitchiq.engine.match_importer import import_match_payload, load_demo_academy_pack

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "static")
SAVED_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "saved")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_PATH = os.path.join(REPO_ROOT, "reports", "evaluation_report.json")
API_AUDIT_LOGS: List[Dict[str, Any]] = runtime_store.list_audit_logs(500)
REGISTERED_WEBHOOKS: List[Dict[str, Any]] = runtime_store.list_webhooks()
live_feed.webhooks = REGISTERED_WEBHOOKS

WEAK_API_KEYS = {
    "change-this-demo-key",
    "changeme",
    "secret",
    "password",
    "demo",
    "test",
    "admin",
    "pitchiq",
}


def validate_production_security_config() -> None:
    """Fails startup cleanly if production mode lacks strong API key enforcement."""
    env_mode = os.getenv("PITCHIQ_ENV", "development").strip().lower()
    if env_mode != "production":
        return
    req_raw = os.getenv("PITCHIQ_REQUIRE_API_KEY", "true").strip().lower()
    if req_raw in ("0", "false", "no"):
        raise RuntimeError("PITCHIQ_REQUIRE_API_KEY cannot be disabled when PITCHIQ_ENV=production.")
    configured_keys = [k.strip() for k in os.getenv("PITCHIQ_API_KEYS", "").split(",") if k.strip()]
    if not configured_keys:
        raise RuntimeError("PITCHIQ_API_KEYS must be configured with strong keys when PITCHIQ_ENV=production.")
    for k in configured_keys:
        if len(k) < 16 or k.lower() in WEAK_API_KEYS:
            raise RuntimeError("Weak or default API key detected in PITCHIQ_API_KEYS for production mode (minimum 16 chars).")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: validate security config, connect active adapter and start background loop
    validate_production_security_config()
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

_allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
ALLOWED_ORIGINS = [o.strip() for o in _allowed_origins_raw.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-API-Key",
        "X-CSRF-Token",
        "X-LLM-Provider",
        "X-LLM-Model",
        "X-LLM-API-Key",
        "X-LLM-Base-URL",
    ],
)

_structured_logger = logging.getLogger("pitchiq.access")
if not _structured_logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    _structured_logger.addHandler(_h)
    _structured_logger.setLevel(logging.INFO)

_RATE_BUCKETS: Dict[str, deque] = defaultdict(deque)

# Mount static files
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

SESSION_COOKIE_NAME = "pitchiq_session"


def _cookie_secure_flag(request: Request) -> bool:
    override = os.getenv("PITCHIQ_COOKIE_SECURE", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False
    is_prod = os.getenv("PITCHIQ_ENV", "development").strip().lower() == "production"
    proto = request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower()
    return is_prod or request.url.scheme == "https" or proto == "https"


def _extract_header_api_key(headers) -> str:
    provided_key = headers.get("X-API-Key", "").strip()
    if not provided_key:
        auth_hdr = headers.get("Authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            provided_key = auth_hdr[7:].strip()
    return provided_key


def _is_valid_api_key(provided_key: str, configured_keys: List[str]) -> bool:
    """Constant-time API key comparison to prevent timing side-channels."""
    if not provided_key or not configured_keys:
        return False
    return any(hmac.compare_digest(provided_key, k) for k in configured_keys)


def _extract_auth_policy() -> tuple[List[str], bool]:
    configured_keys = [k.strip() for k in os.getenv("PITCHIQ_API_KEYS", "").split(",") if k.strip()]
    is_prod = os.getenv("PITCHIQ_ENV", "development").lower() == "production"
    require_key = os.getenv("PITCHIQ_REQUIRE_API_KEY", "false").lower() in ("1", "true", "yes") or is_prod
    return configured_keys, require_key


@app.middleware("http")
async def audit_log_middleware(request: Request, call_next):
    """Enforces API key or HttpOnly cookie session auth, CSRF protection, rate limiting, and security headers."""
    t0 = time.time()
    path = request.url.path
    client_host = request.client.host if request.client else "unknown"

    public_api_paths = ("/api/legal", "/api/auth/session", "/api/auth/login", "/api/auth/logout")
    is_protected_surface = path.startswith("/v1") or (
        path.startswith("/api") and path not in public_api_paths
    )
    if is_protected_surface:
        configured_keys, require_key = _extract_auth_policy()
        provided_key = _extract_header_api_key(request.headers)
        header_valid = _is_valid_api_key(provided_key, configured_keys)
        cookie_token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
        cookie_sess = runtime_store.validate_auth_session(cookie_token) if cookie_token else None

        if (configured_keys or require_key) and not header_valid and cookie_sess is None:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key or session."})

        # Enforce CSRF token on cookie-authenticated mutating calls
        if cookie_sess is not None and not header_valid and request.method in ("POST", "PUT", "PATCH", "DELETE"):
            csrf_hdr = request.headers.get("X-CSRF-Token", "").strip()
            if not csrf_hdr or not hmac.compare_digest(csrf_hdr, cookie_sess["csrf_token"]):
                return JSONResponse(status_code=403, content={"detail": "Missing or invalid CSRF token."})

        rate_limit = int(os.getenv("PITCHIQ_RATE_LIMIT_PER_MIN", "120"))
        if rate_limit > 0:
            bucket_id = provided_key or (cookie_sess["key_fingerprint"] if cookie_sess else client_host)
            now = time.time()
            dq = _RATE_BUCKETS[bucket_id]
            while dq and (now - dq[0]) > 60.0:
                dq.popleft()
            if len(dq) >= rate_limit:
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": "60"},
                    content={"detail": f"Rate limit exceeded ({rate_limit} requests/min)."},
                )
            dq.append(now)

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=()")
    if path.startswith("/v1") or path.startswith("/api"):
        response.headers.setdefault("Cache-Control", "no-store")
    latency_ms = round((time.time() - t0) * 1000.0, 2)
    if path.startswith("/v1") or path.startswith("/api") or path in ("/health", "/metrics"):
        entry = {
            "ts": round(time.time(), 3),
            "level": "INFO",
            "method": request.method,
            "path": path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "client": client_host,
        }
        _structured_logger.info(json.dumps(entry))
        if path.startswith("/v1") or path.startswith("/api"):
            log_row = {
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "timestamp": entry["ts"],
            }
            API_AUDIT_LOGS.append(log_row)
            if len(API_AUDIT_LOGS) > 500:
                API_AUDIT_LOGS.pop(0)
            try:
                runtime_store.append_audit_log(log_row)
            except Exception:
                pass
    return response

# Request Models
class ManualBallRequest(BaseModel):
    batter: str = "Striker"
    bowler: str = "Bowler"
    non_striker: Optional[str] = None
    runs_batter: int = Field(0, ge=0, le=6)
    extra_runs: int = Field(0, ge=0, le=7)
    extra_type: Optional[str] = None # "wide", "noball", "bye", "legbye"
    is_wicket: bool = False
    wicket_kind: str = ""
    dismissed_player: str = ""
    new_batter: Optional[str] = None
    batter_hand: str = "RHB"
    bowler_type: str = "Right-arm Pace"
    shot_zone: Optional[str] = None
    shot_type: Optional[str] = None
    pitch_length: Optional[str] = None
    pitch_line: Optional[str] = None
    speed_kmh: Optional[float] = None
    commentary: Optional[str] = None

class ManualBallEditRequest(BaseModel):
    batter: Optional[str] = None
    bowler: Optional[str] = None
    non_striker: Optional[str] = None
    runs_batter: Optional[int] = Field(None, ge=0, le=6)
    extra_runs: Optional[int] = Field(None, ge=0, le=7)
    extra_type: Optional[str] = None
    is_wicket: Optional[bool] = None
    wicket_kind: Optional[str] = None
    dismissed_player: Optional[str] = None
    new_batter: Optional[str] = None
    batter_hand: Optional[str] = None
    bowler_type: Optional[str] = None
    shot_zone: Optional[str] = None
    shot_type: Optional[str] = None
    pitch_length: Optional[str] = None
    pitch_line: Optional[str] = None
    speed_kmh: Optional[float] = None
    commentary: Optional[str] = None

class InningsTransitionRequest(BaseModel):
    target: Optional[int] = Field(None, ge=0)

class VoiceBallRequest(BaseModel):
    text: str
    batter: Optional[str] = None
    non_striker: Optional[str] = None
    bowler: Optional[str] = None
    batter_hand: str = "RHB"
    bowler_type: str = "Right-arm Pace"
    new_batter: Optional[str] = None
    commit: bool = True

def _extract_llm_config(request: Request) -> Dict[str, Optional[str]]:
    return resolve_llm_config(
        provider=request.headers.get("X-LLM-Provider"),
        model=request.headers.get("X-LLM-Model"),
        api_key=request.headers.get("X-LLM-API-Key"),
        base_url=request.headers.get("X-LLM-Base-URL"),
    )

class AcademyProfileRequest(BaseModel):
    academy_name: str = ""
    coach_name: str = ""
    city: str = ""
    contact: str = ""

class MatchImportRequest(BaseModel):
    content: str
    file_format: str = "auto"
    match_id: Optional[str] = None
    team1: Optional[str] = None
    team2: Optional[str] = None
    venue: Optional[str] = None
    match_format: Optional[str] = None

class BackupRestoreRequest(BaseModel):
    bundle: Optional[Dict[str, Any]] = None
    schema_version: Optional[int] = None
    academy_profile: Optional[Dict[str, Any]] = None
    scored_matches: Optional[List[Dict[str, Any]]] = None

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
    model_config = ConfigDict(extra="forbid")

    format: str = "T20"
    innings: int = Field(1, ge=1)
    over: int = Field(0, ge=0)
    ball: int = Field(1, ge=1, le=6)
    current_score: int = Field(0, ge=0)
    wickets: int = Field(0, ge=0, le=10)
    balls_remaining: Optional[int] = Field(None, ge=0)
    crr: Optional[float] = Field(None, ge=0.0)
    target: int = Field(0, ge=0)
    runs_needed: Optional[int] = Field(None, ge=0)
    rrr: Optional[float] = Field(None, ge=0.0)
    batter: str = ""
    bowler: str = ""
    batter_hand: str = "RHB"
    bowler_type: str = "Right-arm Pace"
    venue: str = "Wankhede Stadium"

    @field_validator("format", mode="before")
    @classmethod
    def _validate_format(cls, v: Any) -> str:
        fmt = str(v or "").upper().strip()
        if fmt not in ("IPL", "T20", "ODI", "TEST"):
            raise ValueError(f"Unsupported format '{v}'. Must be one of: IPL, T20, ODI, TEST.")
        return fmt

    @model_validator(mode="after")
    def _validate_and_derive_rates(self):
        fmt = self.format
        max_inn = 4 if fmt == "TEST" else 2
        if self.innings > max_inn:
            raise ValueError(f"Invalid innings {self.innings} for {fmt}; allowed range is 1-{max_inn}.")

        if fmt in ("IPL", "T20") and self.over > 19:
            raise ValueError(f"Invalid over {self.over} for {fmt}; allowed range is 0-19.")
        if fmt == "ODI" and self.over > 49:
            raise ValueError(f"Invalid over {self.over} for ODI; allowed range is 0-49.")

        if self.innings == 1:
            if self.runs_needed is not None and self.runs_needed > 0:
                raise ValueError("Inconsistent state: 'runs_needed' cannot be > 0 in innings 1.")
            if self.target > 0:
                raise ValueError("Inconsistent state: 'target' cannot be > 0 in innings 1.")
            if self.rrr is not None and self.rrr > 0.0:
                raise ValueError("Inconsistent state: 'rrr' cannot be > 0 in innings 1.")

        if self.runs_needed is not None and self.runs_needed > 0 and self.target == 0:
            raise ValueError("Inconsistent state: 'runs_needed' cannot be > 0 when 'target' is 0.")
        if self.target > 0 and self.runs_needed is not None and self.runs_needed > self.target:
            raise ValueError(
                f"Inconsistent state: 'runs_needed' ({self.runs_needed}) cannot exceed 'target' ({self.target})."
            )
        if (
            self.target > 0
            and self.runs_needed is not None
            and self.current_score <= self.target
            and self.runs_needed != (self.target - self.current_score)
        ):
            raise ValueError(
                f"Inconsistent state: 'runs_needed' ({self.runs_needed}) does not match target - current_score ({self.target - self.current_score})."
            )

        max_balls = 300 if fmt == "ODI" else (600 if fmt == "TEST" else 120)
        if fmt in ("IPL", "T20", "ODI") and self.balls_remaining is not None and self.balls_remaining > max_balls:
            raise ValueError(f"Inconsistent state: 'balls_remaining' ({self.balls_remaining}) cannot exceed {max_balls} for {fmt}.")

        balls_bowled = max(0, int(self.over) * 6 + int(self.ball))
        if self.balls_remaining is None:
            self.balls_remaining = max(0, max_balls - balls_bowled)
        if self.crr is None:
            self.crr = round((self.current_score * 6.0 / balls_bowled), 2) if balls_bowled > 0 else 0.0
        if self.runs_needed is None:
            self.runs_needed = max(0, self.target - self.current_score) if (self.innings in (2, 4) and self.target > 0) else 0
        if self.rrr is None:
            self.rrr = (
                round((self.runs_needed * 6.0 / self.balls_remaining), 2)
                if (self.innings in (2, 4) and self.target > 0 and self.balls_remaining > 0)
                else 0.0
            )
        return self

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

@app.get("/api/legal")
async def get_legal_info():
    """Returns data licensing attribution, disclaimer, and live provider compliance terms."""
    return {
        "cricsheet_attribution": "Historical match and ball-by-ball archives sourced from Cricsheet under the Open Data Commons Attribution License (ODC-By v1.0 for JSON/CSV/YAML; CC BY 4.0 for XML). See docs/DATA_LICENSE.md.",
        "not_a_betting_tool": "PitchIQ is a statistical research and cricket analytics platform. Probabilities and simulations do not constitute financial, wagering, or betting advice.",
        "live_provider_terms": "External live feeds (CricketData.org, Sportmonks, RapidAPI Cricbuzz, Entity Sports) require your own commercial or developer API keys and must comply with each provider's Terms of Service.",
        "public_rss_feed": {
            "source": "https://static.cricinfo.com/rss/livescores.xml (ESPNcricinfo Public Live Scores RSS)",
            "update_rate": "Upstream feed TTL is 2 minutes (<ttl>2</ttl>); PitchIQ polls at 20s intervals when connected.",
            "terms": "Subject to Cricinfo copyright ((c) Cricinfo) and RSS syndication terms; personal/analytical display only, not licensed for commercial redistribution.",
            "scope": "scores only, not ball-by-ball",
        },
        "ball_tracking_disclosure": "3D trajectories use deterministic aerodynamic physics calculations from manual/radar speed parameters; no computer-vision camera tracking is performed.",
    }

@app.get("/legal", response_class=HTMLResponse)
async def legal_page():
    return """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>PitchIQ Legal &amp; Data Attribution</title>
<style>body{font-family:system-ui,sans-serif;background:#0b0f19;color:#e2e8f0;max-width:760px;margin:40px auto;padding:0 20px;line-height:1.6}
h1,h2{color:#38bdf8}section{background:#111827;border:1px solid #1e293b;border-radius:10px;padding:16px 20px;margin:16px 0}
a{color:#34d399}</style></head><body>
<h1>PitchIQ Legal Notice &amp; Data Attribution</h1>
<section><h2>1. Cricsheet Open Data Attribution (ODC-By v1.0)</h2>
<p>Historical cricket ball-by-ball JSON archives are provided by <strong>Cricsheet</strong> under the <strong>Open Data Commons Attribution License (ODC-By v1.0)</strong> (CC BY 4.0 applies to XML files). See <code>docs/DATA_LICENSE.md</code> for full terms.</p></section>
<section><h2>2. Analytical &amp; Educational Disclaimer (Not a Betting Tool)</h2>
<p>PitchIQ is an analytical and educational cricket modeling platform. Win probabilities, score projections, and tactical outputs are statistical estimates and are <strong>not</strong> betting, wagering, or financial advice.</p></section>
<section><h2>3. Commercial Live API &amp; Public RSS Terms</h2>
<p>Optional live data integrations (CricketData.org, Sportmonks, RapidAPI Cricbuzz, Entity Sports) require user-supplied API keys and are governed strictly by each provider's license and redistribution terms.</p>
<p><strong>Public RSS Feed:</strong> Zero-key match discovery reads <code>https://static.cricinfo.com/rss/livescores.xml</code> (<code>&copy; Cricinfo</code>, upstream update rate <code>&lt;ttl&gt;2&lt;/ttl&gt;</code> / ~2 minutes, personal/analytical use only) and is explicitly <strong>scores only, not ball-by-ball</strong>.</p></section>
<section><h2>4. Physics Solver vs. Video Tracking</h2>
<p>3D trajectory plots and LBW paths are generated by a deterministic aerodynamic physics solver from user or radar inputs. PitchIQ contains no computer-vision or broadcast video ball tracking.</p></section>
<p><a href="/">&larr; Return to PitchIQ Dashboard</a></p></body></html>"""

# WebSocket Real-Time Endpoint
@app.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    configured_keys, require_key = _extract_auth_policy()
    if configured_keys or require_key:
        ws_key = (
            _extract_header_api_key(websocket.headers)
            or websocket.query_params.get("api_key", "").strip()
        )
        ws_cookie = websocket.cookies.get(SESSION_COOKIE_NAME, "").strip()
        cookie_ok = bool(ws_cookie and runtime_store.validate_auth_session(ws_cookie))
        if not _is_valid_api_key(ws_key, configured_keys) and not cookie_ok:
            await websocket.close(code=1008)
            return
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

# Manual Live Scorer & Grassroots Coaching Endpoints
@app.post("/api/scorer/submit")
async def submit_manual_ball(req: ManualBallRequest):
    """Submits a delivery from the manual live scorer and pushes through prediction pipeline."""
    if live_feed.adapter_type != "MANUAL":
        await live_feed.switch_adapter("MANUAL", match_id=live_feed.manual_scorer.match_id)
    deliv = live_feed.manual_scorer.submit_ball(
        batter=req.batter,
        bowler=req.bowler,
        non_striker=req.non_striker,
        runs_batter=req.runs_batter,
        extra_runs=req.extra_runs,
        extra_type=req.extra_type,
        is_wicket=req.is_wicket,
        wicket_kind=req.wicket_kind,
        dismissed_player=req.dismissed_player,
        new_batter=req.new_batter,
        batter_hand=req.batter_hand,
        bowler_type=req.bowler_type,
        shot_zone=req.shot_zone,
        shot_type=req.shot_type,
        pitch_length=req.pitch_length,
        pitch_line=req.pitch_line,
        speed_kmh=req.speed_kmh,
        commentary=req.commentary,
        enqueue=False,
    )
    # Process immediately
    packet = await live_feed.process_delivery(deliv)
    live_feed.manual_scorer.record_last_win_prob(
        (packet.get("simulation") or {}).get("win_probability")
    )
    deliv_out = deliv.model_dump() if hasattr(deliv, "model_dump") else deliv.dict()
    return {
        "success": True,
        "delivery": deliv_out,
        "pipeline_packet": packet,
        "scorecard": live_feed.manual_scorer.state_mgr.get_full_scorecard(),
    }

@app.post("/api/scorer/voice")
async def score_voice_delivery(req: VoiceBallRequest):
    """Parses spoken/natural-language coach commands into structured deliveries and optionally scores immediately."""
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=422, detail="Voice command text cannot be empty.")
    parsed = parse_quick_delivery_command(req.text)
    mgr = live_feed.manual_scorer.state_mgr
    batter = (req.batter or "").strip() or (mgr.striker if mgr.striker and mgr.striker != "Striker" else "Batter 1")
    bowler = (req.bowler or "").strip() or (mgr.current_bowler if mgr.current_bowler and mgr.current_bowler != "Bowler" else "Bowler 1")
    manual_req = ManualBallRequest(
        batter=batter,
        non_striker=(req.non_striker or "").strip() or mgr.non_striker,
        bowler=bowler,
        runs_batter=parsed["runs_batter"],
        extra_runs=parsed["extra_runs"],
        extra_type=parsed["extra_type"],
        is_wicket=parsed["is_wicket"],
        wicket_kind=parsed["wicket_kind"],
        new_batter=req.new_batter if parsed["is_wicket"] else None,
        batter_hand=req.batter_hand,
        bowler_type=req.bowler_type,
        shot_zone=parsed["shot_zone"],
        shot_type=parsed["shot_type"],
        pitch_length=parsed["pitch_length"],
        pitch_line=parsed["pitch_line"],
        commentary=req.text,
    )
    if not req.commit:
        return {"success": True, "parsed": parsed, "committed": False}
    res = await submit_manual_ball(manual_req)
    return {"parsed": parsed, "committed": True, **res}

@app.post("/api/scorer/undo")
async def undo_manual_ball():
    """Removes the last scored ball and deterministically recomputes match state & timeline."""
    try:
        res = live_feed.manual_scorer.undo_last_ball()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    await live_feed.resync_manual_deliveries(res["deliveries"])
    return {
        "success": True,
        "deliveries_count": len(res["deliveries"]),
        "scorecard": res["scorecard"],
    }

@app.put("/api/scorer/ball/{ball_index}")
async def edit_manual_ball(ball_index: int, req: ManualBallEditRequest):
    """Corrects an earlier delivery (1-based sequence) and replays full state under MCC laws."""
    updates = req.model_dump(exclude_unset=True) if hasattr(req, "model_dump") else req.dict(exclude_unset=True)
    try:
        res = live_feed.manual_scorer.edit_ball(ball_index, updates)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    await live_feed.resync_manual_deliveries(res["deliveries"])
    return {
        "success": True,
        "edited_index": ball_index,
        "deliveries_count": len(res["deliveries"]),
        "scorecard": res["scorecard"],
    }

@app.post("/api/scorer/swap-strike")
async def swap_scorer_strike():
    """Swaps striker and non-striker without recording a delivery."""
    res = live_feed.manual_scorer.swap_strike()
    return {
        "success": True,
        "striker": res.get("striker"),
        "non_striker": res.get("non_striker"),
        "scorecard": live_feed.manual_scorer.state_mgr.get_full_scorecard(),
    }

@app.post("/api/scorer/innings/complete")
async def complete_scorer_innings(req: Optional[InningsTransitionRequest] = None):
    """Ends current innings and starts the next innings (auto-sets target = score + 1 if omitted)."""
    target_val = req.target if req else None
    sc = live_feed.manual_scorer.start_next_innings(target=target_val)
    return {"success": True, "scorecard": sc}

@app.get("/api/scorer/scorecard")
async def get_scorer_scorecard():
    """Returns full batting, bowling, extras, FOW scorecard and editable delivery list."""
    sc = live_feed.manual_scorer.state_mgr.get_full_scorecard()
    deliveries_out = [
        {
            "ball_index": idx + 1,
            "innings": d.innings,
            "over_ball": f"{d.over}.{d.ball}",
            "batter": d.batter,
            "bowler": d.bowler,
            "runs_batter": d.runs_batter,
            "runs_extras": d.runs_extras,
            "extra_type": d.extra_type,
            "total_runs": d.total_runs,
            "is_wicket": d.is_wicket,
            "wicket_kind": d.wicket_kind,
            "shot_zone": d.shot_zone,
            "pitch_length": d.pitch_length,
        }
        for idx, d in enumerate(live_feed.manual_scorer.state_mgr.deliveries)
    ]
    return {"scorecard": sc, "deliveries": deliveries_out}

@app.get("/api/scorer/matches")
async def list_saved_scored_matches(limit: int = 30):
    """Lists saved grassroots matches persisted in SQLite WAL."""
    return {"matches": runtime_store.list_scored_matches(limit=limit)}

@app.post("/api/scorer/load/{match_id}")
async def load_saved_scored_match(match_id: str):
    """Loads a persisted grassroots match back into ManualScorer and timeline."""
    try:
        rebuilt = live_feed.manual_scorer.load_from_store(match_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if live_feed.adapter_type != "MANUAL":
        await live_feed.switch_adapter("MANUAL", match_id=match_id)
    live_feed.current_match_id = match_id
    live_feed.current_format = live_feed.manual_scorer.format
    await live_feed.resync_manual_deliveries(rebuilt)
    return {
        "success": True,
        "match_id": match_id,
        "deliveries_count": len(rebuilt),
        "scorecard": live_feed.manual_scorer.state_mgr.get_full_scorecard(),
    }

@app.post("/api/scorer/reset")
async def reset_manual_scorer(
    match_id: str = "LIVE_MATCH_01",
    target: int = 0,
    format: str = "T20",
    team1: str = "Home XI",
    team2: str = "Visitors XI",
    venue: str = "Academy Ground",
):
    live_feed.manual_scorer = ManualScorerAdapter(
        match_id=match_id,
        target=target,
        format=format,
        team1=team1,
        team2=team2,
        venue=venue,
        persist=True,
    )
    if live_feed.adapter_type == "MANUAL":
        live_feed.adapter = live_feed.manual_scorer
        live_feed.current_match_id = match_id
        live_feed.current_format = live_feed.manual_scorer.format
        live_feed.win_prob_history = [50.0]
        live_feed.last_win_prob = 0.5
        match_accumulator.reset({
            "match_id": match_id,
            "format": live_feed.manual_scorer.format,
            "team1": team1,
            "team2": team2,
            "venue": venue,
            "adapter_type": "MANUAL",
        })
    return {
        "success": True,
        "match_id": match_id,
        "target": target,
        "format": live_feed.manual_scorer.format,
        "team1": team1,
        "team2": team2,
        "venue": venue,
    }

def _resolve_coach_report_inputs(match_id: Optional[str] = None):
    """Resolves deliveries, metadata, and timeline frames for Coach Report generation."""
    if match_id:
        saved = runtime_store.get_scored_match(match_id)
        if saved:
            tmp = ManualScorerAdapter(
                match_id=saved["match_id"],
                format=saved.get("format", "T20"),
                target=int(saved.get("target") or 0),
                team1=saved.get("team1", "Home XI"),
                team2=saved.get("team2", "Visitors XI"),
                venue=saved.get("venue", "Academy Ground"),
                persist=False,
            )
            tmp.action_log = list(saved.get("actions") or [])
            rebuilt = tmp._replay_action_log()
            ball_wps = [
                act.get("win_probability")
                for act in tmp.action_log
                if act.get("kind") == "BALL"
            ]
            deliveries = []
            for idx, d_obj in enumerate(rebuilt):
                d_row = d_obj.model_dump() if hasattr(d_obj, "model_dump") else d_obj.dict()
                if idx < len(ball_wps) and ball_wps[idx] is not None:
                    d_row["_win_probability"] = ball_wps[idx]
                deliveries.append(d_row)
            frames = match_accumulator.timelines_by_mode.get("MANUAL", []) if live_feed.manual_scorer.match_id == match_id else None
            meta = {
                "match_id": saved["match_id"],
                "format": saved.get("format", "T20"),
                "team1": saved.get("team1", "Home XI"),
                "team2": saved.get("team2", "Visitors XI"),
                "venue": saved.get("venue", "Academy Ground"),
                "provenance": "MANUAL_SCORED",
            }
            return deliveries, meta, frames

        if research_engine.is_ready():
            details = research_engine.get_match_details(match_id)
            if details:
                info = details.get("match_info") or {}
                raw_delivs = details.get("deliveries") or []
                meta = {
                    "match_id": match_id,
                    "format": info.get("format", "T20"),
                    "team1": info.get("team1", "Team 1"),
                    "team2": info.get("team2", "Team 2"),
                    "venue": info.get("venue", "Stadium"),
                    "provenance": "HISTORICAL_DB",
                }
                return raw_delivs, meta, None

    # Default: active manual scorer deliveries if any, else active timeline frames
    if live_feed.manual_scorer.state_mgr.deliveries and (
        live_feed.adapter_type == "MANUAL" or not match_accumulator.timeline
    ):
        ms = live_feed.manual_scorer
        frames = match_accumulator.timelines_by_mode.get("MANUAL", [])
        meta = {
            "match_id": ms.match_id,
            "format": ms.format,
            "team1": ms.team1,
            "team2": ms.team2,
            "venue": ms.venue,
            "provenance": "MANUAL_SCORED",
        }
        return ms.state_mgr.deliveries, meta, frames

    tl = match_accumulator.timeline
    ctx = dict(match_accumulator.match_context or {})
    meta = {
        "match_id": ctx.get("match_id") or live_feed.current_match_id or "ACTIVE_MATCH",
        "format": ctx.get("format") or live_feed.current_format or "T20",
        "team1": ctx.get("team1") or live_feed.current_team1 or "Team 1",
        "team2": ctx.get("team2") or live_feed.current_team2 or "Team 2",
        "venue": ctx.get("venue") or live_feed.current_venue or "Stadium",
        "provenance": live_feed.provenance_badge,
    }
    return [], meta, tl

@app.get("/api/coach/report")
async def get_coach_report(match_id: Optional[str] = None):
    """Generates an evidence-backed post-match coaching & scouting report from recorded deliveries."""
    deliveries, meta, frames = _resolve_coach_report_inputs(match_id=match_id)
    return generate_coach_report(deliveries, match_meta=meta, timeline_frames=frames)

@app.get("/api/coach/report/export")
async def export_coach_report(match_id: Optional[str] = None, format: str = "md"):
    """Exports the Coach Report as downloadable Markdown (.md), printable HTML (.html), or JSON."""
    deliveries, meta, frames = _resolve_coach_report_inputs(match_id=match_id)
    report = generate_coach_report(deliveries, match_meta=meta, timeline_frames=frames)
    safe_mid = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(meta.get("match_id", "match")))
    fmt = format.strip().lower()
    if fmt in ("md", "markdown"):
        md_text = render_coach_report_markdown(report)
        return Response(
            content=md_text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="pitchiq_coach_report_{safe_mid}.md"'},
        )
    if fmt == "html":
        html_text = render_coach_report_html(report)
        return HTMLResponse(content=html_text)
    if fmt == "json":
        return JSONResponse(content=report)
    raise HTTPException(status_code=422, detail="Unsupported export format. Choose 'md', 'html', or 'json'.")

@app.get("/api/coach/scouting")
async def get_coach_scouting(player: Optional[str] = None, team: Optional[str] = None):
    """Generates a pre-match player or opposition scouting dossier across saved & archive matches."""
    return generate_scouting_dossier(player=player, team=team)

@app.get("/api/coach/scouting/export")
async def export_coach_scouting(player: Optional[str] = None, team: Optional[str] = None, format: str = "md"):
    """Exports the Pre-Match Scouting Dossier as Markdown, printable HTML, or JSON."""
    dossier = generate_scouting_dossier(player=player, team=team)
    label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(player or team or "squad"))
    fmt = format.strip().lower()
    if fmt in ("md", "markdown"):
        return Response(
            content=render_scouting_dossier_markdown(dossier),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="pitchiq_scouting_{label}.md"'},
        )
    if fmt == "html":
        return HTMLResponse(content=render_scouting_dossier_html(dossier))
    if fmt == "json":
        return JSONResponse(content=dossier)
    raise HTTPException(status_code=422, detail="Unsupported export format. Choose 'md', 'html', or 'json'.")

class AuthLoginRequest(BaseModel):
    api_key: str


@app.post("/api/auth/login")
async def auth_login(req: AuthLoginRequest, request: Request):
    """Validates workspace API key and issues an HttpOnly, SameSite, Secure server-managed session cookie."""
    configured_keys, require_key = _extract_auth_policy()
    if not configured_keys and not require_key:
        return {"authenticated": True, "auth_required": False, "csrf_token": None}
    if not _is_valid_api_key(req.api_key.strip(), configured_keys):
        raise HTTPException(status_code=401, detail="Invalid API key.")
    ttl = int(os.getenv("PITCHIQ_SESSION_TTL_SECONDS", "28800"))
    key_fp = hashlib.sha256(req.api_key.strip().encode("utf-8")).hexdigest()[:12]
    sess = runtime_store.create_auth_session(key_fingerprint=key_fp, ttl_seconds=ttl)
    resp = JSONResponse(
        content={
            "authenticated": True,
            "auth_required": True,
            "csrf_token": sess["csrf_token"],
            "expires_at": sess["expires_at"],
        }
    )
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=sess["session_token"],
        httponly=True,
        secure=_cookie_secure_flag(request),
        samesite="lax",
        max_age=ttl,
        path="/",
    )
    return resp


@app.post("/api/auth/logout")
async def auth_logout(request: Request):
    """Revokes the active server session and clears the session cookie."""
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    if cookie_token:
        runtime_store.revoke_auth_session(cookie_token)
    resp = JSONResponse(content={"success": True, "authenticated": False})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


@app.post("/api/auth/revoke-all")
async def auth_revoke_all():
    """Revokes all active browser sessions (for key rotation / incident response)."""
    revoked = runtime_store.revoke_all_auth_sessions()
    return {"success": True, "revoked_sessions": revoked}


@app.get("/api/auth/session")
async def get_auth_session(request: Request):
    """Returns non-secret auth status, CSRF token for active cookie sessions, and academy profile."""
    configured_keys, require_key = _extract_auth_policy()
    env_mode = os.getenv("PITCHIQ_ENV", "development").lower()
    auth_required = bool(configured_keys or require_key)
    provided_key = _extract_header_api_key(request.headers)
    header_valid = _is_valid_api_key(provided_key, configured_keys)
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    cookie_sess = runtime_store.validate_auth_session(cookie_token) if cookie_token else None
    authenticated = (not auth_required) or header_valid or (cookie_sess is not None)
    return {
        "auth_required": auth_required,
        "authenticated": authenticated,
        "auth_mode": "header" if header_valid else ("cookie" if cookie_sess is not None else "none"),
        "csrf_token": cookie_sess["csrf_token"] if cookie_sess is not None else None,
        "expires_at": cookie_sess["expires_at"] if cookie_sess is not None else None,
        "env": env_mode,
        "academy_profile": runtime_store.get_academy_profile(),
    }

@app.get("/api/coach/profile")
async def get_coach_profile():
    """Returns the persisted academy/coach branding profile."""
    return {"academy_profile": runtime_store.get_academy_profile()}

@app.put("/api/coach/profile")
async def save_coach_profile(req: AcademyProfileRequest):
    """Saves academy/coach branding stamped onto generated reports and dossiers."""
    saved = runtime_store.save_academy_profile(req.model_dump() if hasattr(req, "model_dump") else req.dict())
    return {"success": True, "academy_profile": saved}

MAX_IMPORT_BYTES = 5 * 1024 * 1024  # 5 MB upload ceiling

@app.post("/api/coach/import")
async def import_coach_match(req: MatchImportRequest):
    """Imports historical Cricsheet JSON or ball-by-ball CSV match data into SQLite."""
    if len(req.content.encode("utf-8", errors="ignore")) > MAX_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="Import payload exceeds 5 MB limit.")
    try:
        res = import_match_payload(
            content=req.content,
            file_format=req.file_format,
            match_id=req.match_id,
            team1=req.team1,
            team2=req.team2,
            venue=req.venue,
            match_format=req.match_format,
            persist=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    # Immediately update fast online Bayesian priors with the newly imported match deliveries
    try:
        fast_stats = continuous_learner.adapt_from_runtime_matches(match_ids=[res.get("match_id")])
        if fast_stats.get("priors_updated"):
            simulator.apply_online_priors(fast_stats.get("batter_priors"), fast_stats.get("bowler_priors"))
        res["fast_learning"] = {
            "priors_updated": fast_stats.get("priors_updated", 0),
            "deliveries_processed": fast_stats.get("deliveries_processed", 0),
        }
    except Exception:
        pass
    return {"success": True, **res}

@app.post("/api/coach/demo-pack")
async def install_coach_demo_pack():
    """Explicitly loads 2 sample Academy matches (DEMO_ACADEMY_01/02) for evaluation."""
    created = load_demo_academy_pack()
    return {"success": True, "matches": created}

@app.get("/api/coach/backup")
async def download_coach_backup():
    """Exports full SQLite academy workspace (profile + all saved matches) as JSON."""
    bundle = runtime_store.export_academy_backup()
    return Response(
        content=json.dumps(bundle, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="pitchiq_academy_backup.json"'},
    )

@app.post("/api/coach/restore")
async def restore_coach_backup(req: BackupRestoreRequest):
    """Restores an academy backup JSON bundle into SQLite."""
    raw = req.bundle if req.bundle is not None else (req.model_dump(exclude_none=True) if hasattr(req, "model_dump") else req.dict(exclude_none=True))
    if len(json.dumps(raw).encode("utf-8", errors="ignore")) > MAX_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="Backup bundle exceeds 5 MB limit.")
    try:
        stats = runtime_store.restore_academy_backup(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"success": True, **stats}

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
    state = req.model_dump()
    bundle = simulator._resolve_bundle(state)
    probs = simulator.get_ball_outcome_probs(state)
    sim_res = simulator.simulate_innings(state, n_sims=5000)
    labels = ["Dot", "1 Run", "2 Runs", "3 Runs", "4 Runs", "5 Runs", "6 Runs", "Wicket", "Extra"]
    return {
        "format": state["format"],
        "model_artifact": bundle["artifact"] if bundle else None,
        "derived_state": {
            "balls_remaining": state["balls_remaining"],
            "crr": state["crr"],
            "runs_needed": state["runs_needed"],
            "rrr": state["rrr"],
        },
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
async def query_natural_language(req: NLQueryRequest, request: Request):
    return query_engine.smart_query(req.query, llm_config=_extract_llm_config(request))

@app.get("/api/query/nl/export")
async def export_nl_query(query: str, request: Request, format: str = "csv"):
    """Exports Natural Language SQL results as CSV or JSON for external analyst tools."""
    import csv as _csv
    import io as _io

    res = query_engine.smart_query(query, llm_config=_extract_llm_config(request))
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error", "Query failed"))
    fmt = format.strip().lower()
    if fmt == "json":
        return JSONResponse(content=res)
    if fmt == "csv":
        buf = _io.StringIO()
        cols = res.get("columns") or []
        writer = _csv.DictWriter(buf, fieldnames=cols)
        if cols:
            writer.writeheader()
            for row in res.get("data") or []:
                writer.writerow({k: row.get(k, "") for k in cols})
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="pitchiq_query_export.csv"'},
        )
    raise HTTPException(status_code=422, detail="Unsupported format. Choose 'csv' or 'json'.")

@app.get("/api/analytics/player/{player_name}")
async def get_player_analytics(player_name: str):
    """Returns full Phase, Pace-vs-Spin, Chasing-vs-Setting, and Dismissal profile."""
    return research_engine.get_player_profile(player_name)

@app.get("/api/analytics/compare")
async def compare_players_endpoint(player_a: str, player_b: str):
    """Compares two batters/bowlers side-by-side plus direct H2H deliveries."""
    return research_engine.compare_players(player_a=player_a, player_b=player_b)

@app.get("/api/analytics/venue")
async def get_venue_analytics(venue: str):
    """Returns ground scoring par, chase win %, phase run rates, and Pace vs Spin wicket share."""
    return research_engine.get_venue_intelligence(venue)

@app.get("/api/fan/pulse")
async def get_fan_pulse():
    """Returns a fan-friendly live pulse story card, chase equation, venue par, and key battle."""
    snap = live_feed.get_current_snapshot()
    latest = (snap.get("latest_delivery") or {}).get("delivery") or (snap.get("latest_delivery") or {})
    venue = snap.get("current_venue") or ""
    venue_stats = research_engine.get_venue_intelligence(venue) if venue else None
    batter = latest.get("batter") or ""
    bowler = latest.get("bowler") or ""
    matchup = research_engine.get_empirical_bayes_matchup(batter, bowler) if (batter and bowler) else None
    return build_fan_pulse(snap, timeline=match_accumulator.timeline, venue_stats=venue_stats, matchup=matchup)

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
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)
        wf_path = os.path.join(REPO_ROOT, "reports", "walk_forward_report.json")
        if os.path.exists(wf_path):
            with open(wf_path, "r", encoding="utf-8") as wf:
                report["walk_forward"] = json.load(wf)
        report["format_registry"] = simulator.format_registry
        return report
    return {"message": "Report not yet generated"}

@app.get("/api/models/formats")
async def get_format_registry():
    """Returns release-gate eligibility per format (only formats passing gates are ui_enabled)."""
    return {"formats": simulator.format_registry}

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

@app.get("/api/live/public-rss")
async def discover_public_rss_scores():
    """
    Zero-key live score discovery via public ESPNcricinfo RSS (static.cricinfo.com/rss/livescores.xml).
    Scope: scores only, not ball-by-ball. Upstream TTL: 2 minutes ((c) Cricinfo terms).
    """
    if os.getenv("ALLOW_PUBLIC_RSS_DISPLAY", "true").lower() not in ("1", "true", "yes"):
        return {
            "status": "DISABLED_FOR_COMMERCIAL_POLICY",
            "scope": "scores only, not ball-by-ball",
            "source": "https://static.cricinfo.com/rss/livescores.xml",
            "update_rate_minutes": 2,
            "terms": "Disabled via ALLOW_PUBLIC_RSS_DISPLAY=false (Cricinfo RSS is personal/analytical display only).",
            "message": "Public RSS disabled by server policy. Configure a commercial ball-by-ball provider key in .env.",
            "active_count": 0,
            "matches": [],
        }
    matches = await adapter_registry.discover_public_rss_matches()
    return {
        "status": "RSS_SCORE_ONLY" if matches else "EMPTY",
        "scope": "scores only, not ball-by-ball",
        "source": "https://static.cricinfo.com/rss/livescores.xml",
        "update_rate_minutes": 2,
        "terms": "Subject to (c) Cricinfo RSS syndication terms; personal/analytical display only.",
        "message": (
            "Public ESPNcricinfo RSS live scores active (scores only, not ball-by-ball; "
            "~2 min upstream TTL; ball-by-ball commentary requires CRICAPI_KEY, SPORTMONKS_TOKEN, RAPIDAPI_KEY, or ENTITY_SPORTS_TOKEN)."
        ),
        "active_count": len(matches),
        "matches": [
            {
                "match_id": m.match_id,
                "provider": m.provider,
                "provider_match_id": m.provider_match_id,
                "format": m.format,
                "team1": m.team1,
                "team2": m.team2,
                "venue": m.venue,
                "series": m.series_name or m.competition,
                "status": m.match_status,
                "badge": "RSS_SCORE_ONLY",
                "is_simulated": False,
                "date": m.date,
            }
            for m in matches
        ],
    }

class CommentaryIngestRequest(BaseModel):
    text: str
    batter: Optional[str] = None
    bowler: Optional[str] = None
    target: int = 0
    format: str = "T20"

@app.post("/api/live/ingest-commentary")
async def ingest_live_commentary_stream(req: CommentaryIngestRequest):
    """
    Parses one or more live ball-by-ball commentary lines (e.g. '14.3 Bumrah to Kohli, FOUR! ...'),
    extracts outcomes and FROM_COMMENTARY fields, and triggers live LightGBM + Monte Carlo updates.
    """
    import re as _re

    if live_feed.adapter_type != "MANUAL":
        live_feed.manual_scorer = ManualScorerAdapter(
            match_id=f"COMMENTARY_{int(time.time())}",
            target=req.target if req.target and req.target > 0 else 0,
            format=req.format or "T20",
        )
        await live_feed.switch_adapter("MANUAL", match_id=live_feed.manual_scorer.match_id)
    if req.target and req.target > 0:
        live_feed.manual_scorer.state_mgr.target = req.target
        live_feed.manual_scorer.target = req.target

    raw_lines = [ln.strip() for ln in req.text.splitlines() if ln.strip()]
    if not raw_lines:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty commentary line.")

    packets = []
    for line in raw_lines:
        intel = commentary_parser.parse(line)
        upper = line.upper()

        # Extract 'Bowler to Batter' if present
        m_pair = _re.search(r"(?:^|\d+\.\d+\s+)([A-Za-z][A-Za-z .'-]{1,40}?)\s+to\s+([A-Za-z][A-Za-z .'-]{1,40}?)(?:,|:|$)", line)
        bowler_name = (m_pair.group(1).strip() if m_pair else None) or req.bowler or live_feed.manual_scorer.state_mgr.current_bowler or "Bowler"
        batter_name = (m_pair.group(2).strip() if m_pair else None) or req.batter or live_feed.manual_scorer.state_mgr.striker or "Striker"

        runs_batter = 0
        extra_runs = 0
        extra_type = None
        is_wicket = False
        wicket_kind = intel.get("dismissal_kind") or ""

        if "WIDE" in upper:
            extra_runs = 1
            extra_type = "wide"
        elif "NO BALL" in upper or "NO-BALL" in upper:
            extra_runs = 1
            extra_type = "noball"
        elif any(w in upper for w in ["OUT!", "WICKET", "BOWLED!", "CAUGHT!", "LBW!", "RUN OUT", "STUMPED"]):
            is_wicket = True
            wicket_kind = wicket_kind or "caught"
        elif "SIX" in upper or " 6 " in f" {upper} ":
            runs_batter = 6
        elif "FOUR" in upper or " 4 " in f" {upper} ":
            runs_batter = 4
        else:
            m_runs = _re.search(r"\b([1-3])\s+RUNS?\b", upper)
            if m_runs:
                runs_batter = int(m_runs.group(1))
            elif "SINGLE" in upper:
                runs_batter = 1
            elif "LEG BYE" in upper:
                extra_runs = 1
                extra_type = "legbye"
            elif "BYE" in upper and "GOODBYE" not in upper:
                extra_runs = 1
                extra_type = "bye"

        deliv = live_feed.manual_scorer.submit_ball(
            batter=batter_name,
            bowler=bowler_name,
            runs_batter=runs_batter,
            extra_runs=extra_runs,
            extra_type=extra_type,
            is_wicket=is_wicket,
            wicket_kind=wicket_kind,
            dismissed_player=batter_name if is_wicket else "",
            enqueue=False,
        )
        deliv.commentary = line
        deliv.shot_type = intel.get("shot_type")
        deliv.shot_zone = intel.get("shot_zone")
        deliv.pitch_length = intel.get("pitch_length")
        deliv.pitch_line = intel.get("pitch_line")
        if intel.get("fielder_involved"):
            deliv.fielders_involved = [intel["fielder_involved"]]
        packet = await live_feed.process_delivery(deliv)
        packets.append(packet)

    return {
        "success": True,
        "provenance_badge": "FROM_COMMENTARY",
        "lines_processed": len(packets),
        "latest_packet": packets[-1],
    }

@app.get("/api/live/status")
async def get_live_status():
    """Returns current feed source, freshness age, staleness warning, and provider telemetry."""
    snap = live_feed.get_current_snapshot()
    age_s = snap.get("last_update_age_s")
    is_stale = bool(snap.get("is_stale")) or (age_s is not None and float(age_s) > 60.0)
    stale_warning = None
    if is_stale and snap.get("operating_mode") == "EXTERNAL_LIVE":
        stale_warning = f"Feed stale: no new delivery for {round(float(age_s or 0), 1)}s"
    elif is_stale:
        stale_warning = f"Feed inactive for {round(float(age_s or 0), 1)}s"
    return {
        "source": snap.get("adapter_type", live_feed.adapter_type),
        "match_id": getattr(live_feed.adapter, "active_match_id", None) or (snap.get("latest_delivery") or {}).get("match_id"),
        "operating_mode": snap.get("operating_mode"),
        "provenance_badge": snap.get("provenance_badge"),
        "connection_status": snap.get("connection_status"),
        "last_update_age_s": age_s,
        "is_stale": is_stale,
        "stale_warning": stale_warning,
        "service_tier": (snap.get("latest_delivery") or {}).get("service_tier"),
        "model_version": snap.get("model_version"),
        "providers": adapter_registry.get_status_report(),
    }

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
        elif req.match_id.startswith("sm_"):
            provider = "SPORTMONKS"
        elif req.match_id.startswith("ent_"):
            provider = "ENTITY_SPORTS"
        elif req.match_id.startswith("rss_"):
            provider = "PUBLIC_RSS"
        elif req.match_id.startswith("DEMO_") or req.match_id.startswith("LIVE_"):
            provider = "SIMULATED"
        else:
            provider = "REPLAY"

    if provider in ["CRICDATA", "CRICBUZZ", "SPORTMONKS", "ENTITY_SPORTS", "PUBLIC_RSS"]:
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
        await live_feed.switch_adapter("REPLAY", match_id=req.match_id)
        return {
            "success": True,
            "status": "CONNECTED",
            "operating_mode": "HISTORICAL_REPLAY",
            "provenance_badge": "REPLAY",
            "match_id": req.match_id,
            "format": live_feed.current_format,
            "venue": live_feed.current_venue,
        }


class SelectMatchRequest(BaseModel):
    match_id: str
    provider_id: Optional[str] = None
    format: Optional[str] = None
    speed: float = 1.0


class AnalystPostRequest(BaseModel):
    text: str
    author: str = "Cricket Analyst"
    role: str = "Analyst"
    source: str = "USER_NOTE"
    ball_seq: Optional[int] = None


@app.get("/api/live/all-sources")
async def get_all_live_sources(include_simulated: bool = True):
    """
    Discovers all available matches across LIVE commercial feeds, public ESPNcricinfo RSS scores,
    and unseen (>=2024) multi-format holdout matches (IPL, T20, ODI, TEST) so the user can choose.
    """
    return await discover_all_sources(include_simulated_holdouts=include_simulated)


@app.post("/api/live/select-match")
async def select_match_to_analyze(req: SelectMatchRequest):
    """Switches the live accumulator to the user's selected live or multi-format replay match."""
    provider = (req.provider_id or "").upper().strip()
    if not provider:
        if req.match_id.startswith("rss_"):
            provider = "PUBLIC_RSS"
        elif req.match_id.startswith("cric_"):
            provider = "CRICDATA"
        elif req.match_id.startswith("cricbuzz_"):
            provider = "CRICBUZZ"
        elif req.match_id.startswith("sm_"):
            provider = "SPORTMONKS"
        elif req.match_id.startswith("ent_"):
            provider = "ENTITY_SPORTS"
        else:
            provider = "REPLAY"

    if provider in ["CRICDATA", "CRICBUZZ", "SPORTMONKS", "ENTITY_SPORTS", "PUBLIC_RSS"]:
        return await live_feed.connect_live_match(provider_id=provider, match_id=req.match_id)

    await live_feed.switch_adapter("REPLAY", match_id=req.match_id, format=req.format or "T20", speed=req.speed)
    if live_feed.connection_status != "CONNECTED":
        raise HTTPException(status_code=404, detail=live_feed.last_error or "Match not found for replay.")
    return {
        "success": True,
        "status": "CONNECTED",
        "operating_mode": live_feed.operating_mode.value,
        "provenance_badge": live_feed.provenance_badge,
        "match_id": live_feed.current_match_id,
        "format": live_feed.current_format,
        "venue": live_feed.current_venue,
        "team1": live_feed.current_team1,
        "team2": live_feed.current_team2,
    }


@app.get("/api/live/analyst-posts")
async def get_live_analyst_posts(refresh: bool = False, limit: int = 12):
    """Fetches public ESPNcricinfo/BBC cricket RSS & analyst/player posts scored by topic and tactical edge."""
    import asyncio
    await asyncio.to_thread(analyst_feed.fetch_public_rss_posts, 4.0, refresh)
    kws = [k for k in (live_feed.current_team1, live_feed.current_team2, live_feed.current_venue) if k]
    return analyst_feed.summarize(match_keywords=kws, limit=limit)


@app.post("/api/live/analyst-posts")
async def submit_analyst_post(req: AnalystPostRequest):
    """Ingests and classifies an analyst or cricketer post immediately into the active accumulator."""
    try:
        entry = analyst_feed.add_post(
            text=req.text,
            author=req.author,
            role=req.role,
            source=req.source,
            ball_seq=req.ball_seq,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    kws = [k for k in (live_feed.current_team1, live_feed.current_team2, live_feed.current_venue) if k]
    return {"post": entry, "summary": analyst_feed.summarize(match_keywords=kws, limit=12)}


@app.get("/api/live/timeline")
async def get_live_timeline(limit: int = 120, mode: Optional[str] = None):
    """Returns source-isolated indexed ball-by-ball timeline markers for rewinding to previous balls."""
    target_mode = mode or match_accumulator.active_mode
    items = match_accumulator.get_index_summary(limit=limit, mode=target_mode)
    return {
        "match_id": live_feed.current_match_id,
        "format": live_feed.current_format,
        "timeline_mode": target_mode,
        "total_balls": len(match_accumulator.timelines_by_mode.get(str(target_mode).upper(), [])),
        "timeline": items,
    }


@app.get("/api/live/ball/{ball_seq}")
async def get_timeline_ball_snapshot(ball_seq: int, mode: Optional[str] = None):
    """Returns the complete analytical snapshot for a specific previous delivery sequence number."""
    target_mode = mode or match_accumulator.active_mode
    frame = match_accumulator.get_frame(ball_seq, mode=target_mode)
    if not frame:
        raise HTTPException(status_code=404, detail=f"Ball snapshot {ball_seq} not found in {target_mode} timeline.")
    return frame

# Autonomous Continuous Learning Endpoints
@app.post("/api/model/adapt")
async def trigger_model_adaptation():
    """Executes regression-gated incremental adaptation + online priors and hot-reloads simulator."""
    res = continuous_learner.run_daily_adaptation()
    simulator.load_model()
    return res

@app.post("/api/model/learn-fast")
async def trigger_fast_online_learning(match_id: Optional[str] = None):
    """Updates Bayesian player priors instantaneously from newly scored/imported matches."""
    res = continuous_learner.adapt_from_runtime_matches(match_ids=[match_id] if match_id else None)
    if res.get("priors_updated"):
        simulator.apply_online_priors(res.get("batter_priors"), res.get("bowler_priors"))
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
async def chat_with_copilot(req: AIChatRequest, request: Request):
    """Answers user tactical and coaching prompts grounded in live match, SQLite, and DuckDB evidence."""
    state = dict(req.match_state or live_feed.last_delivery or {})
    if "active_coach_report" not in state:
        deliveries, meta, frames = _resolve_coach_report_inputs()
        if deliveries or frames:
            state["active_coach_report"] = generate_coach_report(
                deliveries, match_meta=meta, timeline_frames=frames, include_cross_match_trends=False
            )
    advice = ai_copilot.get_tactical_copilot_advice(state, user_query=req.message, llm_config=_extract_llm_config(request))
    return advice

@app.get("/api/ai/status")
async def get_ai_status(request: Request):
    """Returns active LLM provider status (BYOK cloud or local Ollama), active model, and available local models."""
    return get_provider_status(_extract_llm_config(request))

@app.post("/api/ai/test")
async def test_ai_connection(request: Request):
    """Tests configured BYOK LLM provider or local Ollama connectivity cleanly."""
    cfg = _extract_llm_config(request)
    txt, meta = generate_text("Reply strictly with: OK", system="Health ping.", config=cfg, timeout=5.0, max_tokens=16, temperature=0.0)
    return {
        "ok": bool(meta.get("used_llm")),
        "provider": meta.get("provider"),
        "model": meta.get("model"),
        "reply": txt or None,
        "error": meta.get("error"),
    }

class MatchBriefRequest(BaseModel):
    match_details: Dict[str, Any]

@app.post("/api/ai/brief")
async def generate_match_brief(req: MatchBriefRequest):
    """Synthesizes executive tactical summary and match dossier for analysts."""
    return ai_copilot.synthesize_match_brief(req.match_details)


# =========================================================================
# VERSIONED PLATFORM API (/v1/*) — PRODUCTION CONTRACT & AUDIT LOGGING
# =========================================================================

class V1SimulateRequest(BaseModel):
    state: Dict[str, Any] = Field(default_factory=dict)
    n_sims: int = Field(5000, ge=100, le=20000)
    seed: Optional[int] = None
    lineup: Optional[List[Dict[str, Any]]] = None

class V1DlsRequest(BaseModel):
    team1_score: int = Field(..., ge=0)
    overs_team1_max: float = Field(20.0, gt=0)
    overs_team2_max: float = Field(20.0, gt=0)
    wickets_lost: int = Field(0, ge=0, le=10)
    overs_left_after_stop: Optional[float] = None
    format: str = "T20"

class V1WebhookRequest(BaseModel):
    url: str
    events: List[str] = Field(default_factory=lambda: ["WICKET", "WIN_PROB_SWING", "MILESTONE"])
    min_wpa_swing_pts: float = 5.0

    @field_validator("url")
    @classmethod
    def _validate_webhook_url(cls, v: str) -> str:
        from pitchiq.engine.webhook_security import validate_safe_webhook_url
        return validate_safe_webhook_url(v)

class V1CommentaryRequest(BaseModel):
    text: str

class V1FieldEfficiencyRequest(BaseModel):
    fielders: List[Dict[str, Any]]
    phase: str = "middle"


@app.get("/v1/matches")
async def v1_list_matches(limit: int = 25):
    """Lists historical replay matches and currently discovered live matches."""
    live = await live_scanner.discover_live_matches_async()
    return {
        "api_version": "v1",
        "live_discovery": live,
        "historical_matches": replay_engine.get_available_matches(limit=limit),
    }


@app.get("/v1/matches/{match_id}/state")
async def v1_match_state(match_id: str):
    """Returns current live match state snapshot with provenance, age, and staleness."""
    snap = live_feed.get_current_snapshot()
    return {"api_version": "v1", "match_id": match_id, **snap}


@app.get("/v1/matches/{match_id}/deliveries")
async def v1_match_deliveries(match_id: str, limit: int = 100):
    """Returns recorded or historical deliveries for a match."""
    recorded = feed_recorder.load_recording(match_id)
    if recorded:
        return {
            "api_version": "v1",
            "source": "RECORDED_FEED",
            "match_id": match_id,
            "deliveries": [r.get("canonical_delivery") for r in recorded[-limit:]],
        }
    details = research_engine.get_match_details(match_id)
    if details:
        return {
            "api_version": "v1",
            "source": "HISTORICAL_DUCKDB",
            "match_id": match_id,
            "deliveries": details.get("deliveries", [])[-limit:],
        }
    return {"api_version": "v1", "source": "NONE", "match_id": match_id, "deliveries": []}


@app.get("/v1/players/{batter}/matchups")
async def v1_player_matchups(batter: str, bowler: str = "JJ Bumrah"):
    """Returns Empirical Bayes shrunk matchup statistics with sample sizes."""
    res = research_engine.get_empirical_bayes_matchup(batter, bowler)
    return {"api_version": "v1", "batter": batter, "bowler": bowler, "matchup": res}


@app.post("/v1/simulate")
async def v1_simulate(req: V1SimulateRequest):
    """Deterministic what-if Monte Carlo simulation over batting order, state, and seed."""
    t0 = time.time()
    sim = simulator.simulate_innings(
        state=req.state,
        n_sims=req.n_sims,
        seed=req.seed,
        lineup=req.lineup,
    )
    return {
        "api_version": "v1",
        "model_version": "0.2.0",
        "seed": req.seed,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
        "result": sim,
    }


@app.post("/v1/dls")
async def v1_dls_reset(req: V1DlsRequest):
    """Computes DLS-style resource target reset for rain-interrupted ODI/T20 matches."""
    return {
        "api_version": "v1",
        **simulator.compute_dls_target(
            team1_score=req.team1_score,
            overs_team1_max=req.overs_team1_max,
            overs_team2_max=req.overs_team2_max,
            wickets_lost=req.wickets_lost,
            overs_left_after_stop=req.overs_left_after_stop,
            format_name=req.format,
        ),
    }


@app.post("/v1/commentary/parse")
async def v1_parse_commentary(req: V1CommentaryRequest):
    """Extracts shot zone, shot type, pitch length/line, and dismissal from commentary text."""
    return {"api_version": "v1", **commentary_parser.parse(req.text)}


@app.post("/v1/field/efficiency")
async def v1_field_efficiency(req: V1FieldEfficiencyRequest):
    """Computes theoretical field classification and efficiency metrics."""
    return {"api_version": "v1", **field_optimizer.estimate_field_efficiency(req.fielders, phase=req.phase)}


@app.post("/v1/webhooks")
async def v1_register_webhook(req: V1WebhookRequest):
    """Registers an alert webhook subscription durably for wickets, milestones, and WPA swings."""
    hook = {
        "webhook_id": f"wh_{len(REGISTERED_WEBHOOKS) + 1}_{int(time.time())}",
        "url": req.url,
        "events": req.events,
        "min_wpa_swing_pts": req.min_wpa_swing_pts,
        "created_at": time.time(),
    }
    runtime_store.add_webhook(hook)
    REGISTERED_WEBHOOKS.append(hook)
    live_feed.webhooks = REGISTERED_WEBHOOKS
    return {"api_version": "v1", "registered": True, "webhook": hook}


@app.get("/v1/webhooks")
async def v1_list_webhooks():
    hooks = runtime_store.list_webhooks()
    return {
        "api_version": "v1",
        "webhooks": hooks,
        "recent_alerts": live_feed.alert_history,
        "recent_deliveries": runtime_store.list_webhook_deliveries(25),
    }


@app.get("/v1/models")
async def v1_models():
    """Returns active model versions, published calibration/ECE, and release-gate metrics."""
    card = await get_model_card()
    eval_rep = await get_evaluation_report()
    return {"api_version": "v1", "model_card": card, "evaluation": eval_rep}


@app.get("/v1/audit-logs")
async def v1_audit_logs(limit: int = 50):
    """Returns durable audit log entries for recent API calls."""
    logs = runtime_store.list_audit_logs(limit=limit)
    return {"api_version": "v1", "count": len(logs), "logs": logs}


@app.get("/api/live/discrepancies")
async def get_feed_discrepancies(match_id: Optional[str] = None):
    """Returns dual-provider arbitration discrepancies and late-event corrections."""
    return {
        "discrepancies": cross_check_arbitrator.get_discrepancies(match_id=match_id),
        "corrections_count": len(cross_check_arbitrator.corrections_stream),
    }


@app.websocket("/v1/matches/{match_id}/stream")
async def v1_websocket_stream(websocket: WebSocket, match_id: str):
    """Versioned v1 WebSocket live stream endpoint."""
    await websocket_live_endpoint(websocket)
