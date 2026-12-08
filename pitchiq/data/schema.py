"""
PitchIQ Canonical Schemas for Multi-Format Cricket Data
Defines strongly typed, validated Pydantic models for T20, ODI, and Test matches:
1. CanonicalDelivery: Ball-by-ball delivery event with deduplication keys and spatial/context fields.
2. CanonicalMatch: Multi-format match metadata, playing XIs, toss, and conditions.
3. CanonicalInnings: Innings state, powerplay phases, fall of wickets, partnerships.
4. CanonicalPlayer & CanonicalTeam: Entity models with normalized names and roles.
5. MatchEvent, MatchPrediction, & AnalyticsSnapshot: Persistent event stream and predictive records.
"""

from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field
import time
import hashlib


class MatchFormat:
    """Supported cricket match formats."""
    T20 = "T20"
    ODI = "ODI"
    TEST = "TEST"
    FIRST_CLASS = "FIRST_CLASS"
    THE_HUNDRED = "THE_HUNDRED"


class MatchStatus:
    """Supported match progression states."""
    UPCOMING = "UPCOMING"
    LIVE = "LIVE"
    IN_PROGRESS = "IN_PROGRESS"
    INNINGS_BREAK = "INNINGS_BREAK"
    RAIN_DELAY = "RAIN_DELAY"
    COMPLETED = "COMPLETED"
    ABANDONED = "ABANDONED"



class CanonicalDelivery(BaseModel):
    """
    Standardized, provider-agnostic delivery event representation.
    Supports T20, ODI, and Test cricket with full situational awareness.
    """
    # Identifiers & Provenance
    event_id: Optional[str] = Field(None, description="Unique delivery event identifier or deduplication hash")
    match_id: str = Field(..., description="Unique match identifier")
    provider: str = Field("MANUAL", description="Source provider: CRICDATA, SPORTMONKS, ROANUZ, MANUAL, REPLAY")
    provider_event_id: Optional[str] = Field(None, description="Provider-supplied unique event identifier")
    format: str = Field("T20", description="Match format: T20, ODI, TEST")
    ball_seq: int = Field(0, ge=0, description="Monotonic delivery sequence index across the innings")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of delivery receipt")

    # Match Location in Innings & Over
    innings: int = Field(..., ge=1, le=4, description="Innings number (1-2 for limited overs, 1-4 for Test)")
    over: int = Field(..., ge=0, le=400, description="Completed over count (0-indexed; up to 400 for Test)")
    ball: int = Field(..., ge=1, le=20, description="Ball within current over (1-indexed)")
    is_legal: bool = Field(True, description="False if delivery was a wide or no-ball")

    # Players Active
    batter: str = Field(..., min_length=1, description="Striker batter name")
    bowler: str = Field(..., min_length=1, description="Current bowler name")
    non_striker: Optional[str] = Field("Non-striker", description="Non-striker name")
    batter_id: Optional[str] = Field(None, description="Canonical or provider batter ID")
    bowler_id: Optional[str] = Field(None, description="Canonical or provider bowler ID")
    non_striker_id: Optional[str] = Field(None, description="Canonical or provider non-striker ID")
    batter_hand: Optional[str] = Field("RHB", description="Batting hand: RHB or LHB")
    bowler_type: Optional[str] = Field("Right-arm Pace", description="Bowling style")

    # Runs & Extras
    runs_batter: int = Field(0, ge=0, le=6, description="Runs scored off the bat")
    runs_extras: int = Field(0, ge=0, le=10, description="Total extra runs conceded on delivery")
    total_runs: int = Field(0, ge=0, le=12, description="Total runs scored on this delivery")
    extra_type: Optional[str] = Field("", description="Extra classification: wide, noball, bye, legbye, penalty")

    # Dismissals & Fielding
    is_wicket: bool = Field(False, description="Whether a dismissal occurred")
    wicket_kind: Optional[str] = Field("", description="Method of dismissal: bowled, caught, lbw, run out, stumped, etc.")
    dismissed_player: Optional[str] = Field("", description="Name of player dismissed if wicket fell")
    dismissed_player_id: Optional[str] = Field(None, description="ID of dismissed player")
    fielders_involved: List[str] = Field(default_factory=list, description="Fielders assisting in dismissal (catches, runouts)")

    # Situational Context
    current_score: int = Field(0, ge=0, description="Cumulative innings score before/at delivery")
    wickets: int = Field(0, ge=0, le=10, description="Cumulative wickets lost before/at delivery")
    balls_remaining: int = Field(120, ge=0, le=1000, description="Legal balls remaining in innings")
    target: int = Field(0, ge=0, description="Target score if chasing in innings 2 or 4")
    runs_needed: int = Field(0, ge=0, description="Runs needed to win if chasing")
    crr: float = Field(0.0, ge=0.0, description="Current run rate")
    rrr: float = Field(0.0, ge=0.0, description="Required run rate")
    phase: Optional[str] = Field("middle", description="Match phase: powerplay, middle, or death")

    # Spatial & Telemetry (Populated when provided by feed or physics solver)
    speed_kmh: Optional[float] = Field(None, description="Measured or simulated delivery speed in km/h")
    shot_type: Optional[str] = Field(None, description="Shot classification (cover drive, pull, cut, etc.)")
    shot_zone: Optional[str] = Field(None, description="Scoring ground zone (point, midwicket, long-off, etc.)")
    pitch_line: Optional[str] = Field(None, description="Delivery pitch line (outside off, middle, down leg)")
    pitch_length: Optional[str] = Field(None, description="Delivery length (yorker, full, good, short)")

    # Review, Commentary & Narrative
    review_status: Optional[str] = Field(None, description="DRS status: None, reviewed, upheld, overturned")
    commentary: Optional[str] = Field(None, description="Raw or AI-generated ball-by-ball commentary")

    def model_post_init(self, __context: Any) -> None:
        """Generates deterministic deduplication event ID if not explicitly provided."""
        if not self.event_id:
            raw_key = f"{self.match_id}_{self.innings}_{self.over}_{self.ball}_{self.runs_batter}_{self.runs_extras}_{self.is_wicket}"
            self.event_id = hashlib.sha256(raw_key.encode()).hexdigest()[:16]


class CanonicalPlayer(BaseModel):
    """Normalized player profile."""
    player_id: str
    name: str
    batting_style: str = "Right-hand bat"
    bowling_style: str = "Right-arm medium"
    playing_role: str = "Player"
    is_captain: bool = False
    is_keeper: bool = False


class CanonicalTeam(BaseModel):
    """Team details and squad configuration."""
    team_id: str
    name: str
    short_name: str
    playing_xi: List[str] = Field(default_factory=list)
    substitutes: List[str] = Field(default_factory=list)


class CanonicalMatch(BaseModel):
    """
    Universal match specification for T20, ODI, and Test fixtures.
    """
    match_id: str
    provider: str = "MANUAL"
    provider_match_id: Optional[str] = None
    format: str = Field("T20", description="T20, ODI, or TEST")
    competition: str = "Cricket League"
    series_name: Optional[str] = None
    match_number: Optional[str] = None
    season: int = 2024
    date: str = "2024-05-01"
    venue: str = "Wankhede Stadium"
    city: Optional[str] = "Mumbai"

    # Teams
    team1: str = "Team A"
    team2: str = "Team B"
    team1_short: Optional[str] = "T1"
    team2_short: Optional[str] = "T2"

    # Toss & Playing Conditions
    toss_winner: Optional[str] = ""
    toss_decision: Optional[str] = "bat"
    weather: Optional[str] = "Clear"
    pitch_condition: Optional[str] = "Dry"

    # Match Status & Officiating
    match_status: str = Field("LIVE", description="UPCOMING, LIVE, IN_PROGRESS, INNINGS_BREAK, RAIN_DELAY, COMPLETED")
    current_innings: int = 1
    day_number: Optional[int] = 1 # For Test cricket
    session_number: Optional[int] = 1 # For Test cricket
    umpires: List[str] = Field(default_factory=list)
    referee: Optional[str] = ""

    # Scores & Result
    winner: Optional[str] = ""
    result_margin: Optional[str] = ""
    target_score: Optional[int] = 0
    dls_applied: bool = False
    revised_target: Optional[int] = None
    revised_overs: Optional[float] = None
    player_of_match: Optional[str] = ""


# Backward-compatibility alias
CanonicalMatchInfo = CanonicalMatch


class CanonicalInnings(BaseModel):
    """Aggregated innings scorecard and phase statistics."""
    match_id: str
    innings_num: int
    batting_team: str
    bowling_team: str
    total_runs: int = 0
    wickets: int = 0
    overs_completed: float = 0.0
    legal_balls: int = 0
    is_declared: bool = False # For Test cricket
    is_completed: bool = False
    target: Optional[int] = None
    powerplay_overs: List[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5, 6])


class MatchEvent(BaseModel):
    """Immutable match event log for auditability and event replay."""
    event_id: str
    match_id: str
    timestamp: float = Field(default_factory=time.time)
    event_type: str = Field(..., description="TOSS, INNINGS_START, DELIVERY, WICKET, REVIEW, RAIN_DELAY, INNINGS_END, RESULT")
    payload: Dict[str, Any] = Field(default_factory=dict)


class MatchPrediction(BaseModel):
    """Snapshot of predictive models for audit and drift tracking."""
    prediction_id: str
    match_id: str
    innings: int
    over: int
    ball: int
    timestamp: float = Field(default_factory=time.time)
    model_version: str
    outcome_probabilities: Dict[str, float]
    win_probability: float
    projected_score_p50: int
    projected_score_p10: int
    projected_score_p90: int
    pressure_index: int


class AnalyticsSnapshot(BaseModel):
    """Aggregated analytical telemetry snapshot."""
    snapshot_id: str
    match_id: str
    timestamp: float = Field(default_factory=time.time)
    over: int
    ball: int
    current_score: int
    wickets: int
    crr: float
    rrr: float
    momentum_indicator: float
    collapse_risk_score: float
    batting_lead_scorer: Optional[str] = None
    bowling_key_bowler: Optional[str] = None
