"""
PitchIQ Canonical Delivery & Match Schema
Validated using Pydantic for cross-adapter compatibility.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field
import time

class CanonicalDelivery(BaseModel):
    match_id: str = Field(..., description="Unique match identifier")
    innings: int = Field(..., ge=1, le=4, description="Innings number (1 or 2 for limited overs)")
    over: int = Field(..., ge=0, le=49, description="Completed over count (0-indexed)")
    ball: int = Field(..., ge=1, le=12, description="Ball within current over (1-indexed)")
    batter: str = Field(..., min_length=1, description="Striker batter name")
    bowler: str = Field(..., min_length=1, description="Current bowler name")
    non_striker: Optional[str] = Field("Non-striker", description="Non-striker name")
    runs_batter: int = Field(0, ge=0, le=6, description="Runs scored by batter off bat")
    runs_extras: int = Field(0, ge=0, le=7, description="Extra runs (wides, noballs, byes, legbyes)")
    total_runs: int = Field(0, ge=0, le=10, description="Total runs scored on this delivery")
    is_wicket: bool = Field(False, description="Whether a dismissal occurred")
    wicket_kind: Optional[str] = Field("", description="Dismissal method: bowled, caught, lbw, run out, stumped, etc.")
    dismissed_player: Optional[str] = Field("", description="Name of player dismissed if wicket fell")
    batter_hand: Optional[str] = Field("RHB", description="Batting hand: RHB or LHB")
    bowler_type: Optional[str] = Field("Right-arm Pace", description="Bowling style")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of delivery receipt")

    # Game context
    current_score: int = Field(0, ge=0, description="Cumulative innings score before/at delivery")
    wickets: int = Field(0, ge=0, le=10, description="Cumulative wickets lost before/at delivery")
    balls_remaining: int = Field(120, ge=0, le=300, description="Legal balls remaining in innings")
    target: int = Field(0, ge=0, description="Target score if chasing in innings 2")
    runs_needed: int = Field(0, ge=0, description="Runs needed to win if chasing")
    phase: Optional[str] = Field("middle", description="Match phase: powerplay, middle, or death")

class CanonicalMatchInfo(BaseModel):
    match_id: str
    season: int = 2024
    date: str = "2024-05-01"
    venue: str = "Wankhede Stadium"
    city: Optional[str] = "Mumbai"
    team1: str = "Team A"
    team2: str = "Team B"
    toss_winner: Optional[str] = ""
    toss_decision: Optional[str] = "bat"
    winner: Optional[str] = ""
    target_score: Optional[int] = 0
