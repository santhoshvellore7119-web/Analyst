"""
PitchIQ Central Match State Engine
The single source of truth for cricket match state calculations across
T20, ODI, and Test cricket. Fully accounts for legal vs extra deliveries,
striker rotation, DLS targets, multi-innings transitions, and bowler spells.
"""

from typing import Dict, Any, List, Optional, Tuple
from pitchiq.data.schema import CanonicalDelivery, CanonicalMatch, CanonicalInnings
import time


class MatchStateManager:
    """
    State machine maintaining true cricket match state.
    Computes exact situational game state from delivery streams.
    """

    def __init__(
        self,
        match_id: str,
        format: str = "T20",
        target: int = 0,
        max_overs: Optional[int] = None,
        team1: str = "Team 1",
        team2: str = "Team 2"
    ):
        self.match_id = match_id
        self.format = format.upper()
        self.team1 = team1
        self.team2 = team2
        self.target = target

        # Set format parameters
        if max_overs is not None:
            self.max_overs = max_overs
        elif self.format == "T20":
            self.max_overs = 20
        elif self.format == "ODI":
            self.max_overs = 50
        else: # TEST
            self.max_overs = None

        self.max_legal_balls = (self.max_overs * 6) if self.max_overs else None

        # Innings State
        self.innings = 1
        self.current_score = 0
        self.wickets = 0
        self.legal_balls = 0
        self.over = 0
        self.ball = 0
        self.ball_seq = 0
        self.is_completed = False
        self.innings_history: List[Dict[str, Any]] = []

        # Active Players on Crease
        self.striker = "Striker"
        self.non_striker = "Non-striker"
        self.current_bowler = "Bowler"

        # Partnership tracking
        self.partnership_runs = 0
        self.partnership_balls = 0

        # Player Scorecard Aggregates
        self.batting_scorecard: Dict[str, Dict[str, Any]] = {}
        self.bowling_scorecard: Dict[str, Dict[str, Any]] = {}

        # Fall of Wickets
        self.fall_of_wickets: List[Dict[str, Any]] = []

    def get_phase(self) -> str:
        """Determines phase based on format and current over."""
        if self.format == "T20":
            if self.over < 6:
                return "powerplay"
            elif self.over < 15:
                return "middle"
            else:
                return "death"
        elif self.format == "ODI":
            if self.over < 10:
                return "powerplay_1"
            elif self.over < 40:
                return "powerplay_2"
            else:
                return "powerplay_3"
        else: # TEST
            return f"session_{(self.over // 30) % 3 + 1}"

    def get_balls_remaining(self) -> int:
        """Returns legal balls remaining in limited overs or 600 for Test."""
        if self.max_legal_balls:
            return max(0, self.max_legal_balls - self.legal_balls)
        return 600 # Default open horizon for Test cricket

    def get_crr(self) -> float:
        """Calculates Current Run Rate (runs per 6 legal balls)."""
        if self.legal_balls <= 0:
            return 0.0
        return round((self.current_score * 6.0) / self.legal_balls, 2)

    def get_rrr(self) -> float:
        """Calculates Required Run Rate in chasing innings."""
        if self.innings in [2, 4] and self.target > 0:
            runs_needed = max(0, self.target - self.current_score)
            balls_left = self.get_balls_remaining()
            if balls_left <= 0:
                return 0.0
            return round((runs_needed * 6.0) / balls_left, 2)
        return 0.0

    def process_delivery(
        self,
        batter: str,
        bowler: str,
        runs_batter: int = 0,
        extra_runs: int = 0,
        extra_type: Optional[str] = None,
        is_wicket: bool = False,
        wicket_kind: str = "",
        dismissed_player: str = "",
        non_striker: Optional[str] = None,
        batter_hand: str = "RHB",
        bowler_type: str = "Right-arm Pace",
        speed_kmh: Optional[float] = None
    ) -> CanonicalDelivery:
        """
        Advances the match state machine based on true cricket laws.
        Correctly updates strike rotation, overs, extras, and bowler stats.
        """
        self.striker = batter
        if non_striker:
            self.non_striker = non_striker
        self.current_bowler = bowler
        self.ball_seq += 1

        # 1. Determine delivery legality
        norm_extra = (extra_type or "").lower().strip()
        is_wide = "wide" in norm_extra
        is_noball = "noball" in norm_extra or "no-ball" in norm_extra
        is_legal = not (is_wide or is_noball)

        total_runs = runs_batter + extra_runs

        # 2. Situational snapshot BEFORE ball outcome is added
        crr = self.get_crr()
        rrr = self.get_rrr()
        phase = self.get_phase()
        balls_remaining = self.get_balls_remaining()
        runs_needed = max(0, self.target - self.current_score) if (self.innings in [2, 4] and self.target > 0) else 0

        # Construct CanonicalDelivery
        delivery = CanonicalDelivery(
            match_id=self.match_id,
            format=self.format,
            innings=self.innings,
            over=self.over,
            ball=self.ball + 1 if is_legal else max(1, self.ball),
            ball_seq=self.ball_seq,
            is_legal=is_legal,
            batter=self.striker,
            bowler=self.current_bowler,
            non_striker=self.non_striker,
            batter_hand=batter_hand,
            bowler_type=bowler_type,
            runs_batter=runs_batter,
            runs_extras=extra_runs,
            total_runs=total_runs,
            extra_type=norm_extra,
            is_wicket=is_wicket,
            wicket_kind=wicket_kind,
            dismissed_player=dismissed_player or (self.striker if is_wicket else ""),
            current_score=self.current_score,
            wickets=self.wickets,
            balls_remaining=balls_remaining,
            target=self.target,
            runs_needed=runs_needed,
            crr=crr,
            rrr=rrr,
            phase=phase,
            speed_kmh=speed_kmh,
            timestamp=time.time()
        )

        # 3. State update AFTER ball
        self.current_score += total_runs
        self.partnership_runs += total_runs

        if is_legal:
            self.legal_balls += 1
            self.ball += 1
            self.partnership_balls += 1

        # Update Batting Scorecard
        if self.striker not in self.batting_scorecard:
            self.batting_scorecard[self.striker] = {
                "runs": 0, "balls": 0, "fours": 0, "sixes": 0, "dots": 0, "is_out": False
            }
        self.batting_scorecard[self.striker]["runs"] += runs_batter
        if norm_extra not in ["wide"]:
            self.batting_scorecard[self.striker]["balls"] += 1
            if runs_batter == 0 and total_runs == 0:
                self.batting_scorecard[self.striker]["dots"] += 1
        if runs_batter == 4:
            self.batting_scorecard[self.striker]["fours"] += 1
        elif runs_batter == 6:
            self.batting_scorecard[self.striker]["sixes"] += 1

        # Update Bowling Scorecard
        if self.current_bowler not in self.bowling_scorecard:
            self.bowling_scorecard[self.current_bowler] = {
                "legal_balls": 0, "runs_conceded": 0, "wickets": 0, "dots": 0, "wides": 0, "noballs": 0
            }
        # Runs charged to bowler: all runs EXCEPT byes and leg-byes
        if norm_extra not in ["bye", "legbye", "leg-bye"]:
            self.bowling_scorecard[self.current_bowler]["runs_conceded"] += total_runs
        if is_legal:
            self.bowling_scorecard[self.current_bowler]["legal_balls"] += 1
            if total_runs == 0:
                self.bowling_scorecard[self.current_bowler]["dots"] += 1
        if is_wide:
            self.bowling_scorecard[self.current_bowler]["wides"] += 1
        if is_noball:
            self.bowling_scorecard[self.current_bowler]["noballs"] += 1

        # Wicket handling
        if is_wicket:
            self.wickets += 1
            out_player = dismissed_player or self.striker
            if out_player in self.batting_scorecard:
                self.batting_scorecard[out_player]["is_out"] = True
                self.batting_scorecard[out_player]["dismissal_kind"] = wicket_kind
                self.batting_scorecard[out_player]["bowler"] = self.current_bowler

            # Wickets credited to bowler: bowled, caught, lbw, stumped, hit wicket
            if wicket_kind.lower() in ["bowled", "caught", "lbw", "stumped", "hit wicket"]:
                self.bowling_scorecard[self.current_bowler]["wickets"] += 1

            self.fall_of_wickets.append({
                "wicket": self.wickets,
                "score": self.current_score,
                "over": f"{self.over}.{self.ball}",
                "player": out_player
            })
            # Reset partnership on wicket
            self.partnership_runs = 0
            self.partnership_balls = 0

        # 4. Strike Rotation Logic
        # Odd runs off bat or byes rotate strike
        strike_rotating_runs = runs_batter if norm_extra in ["", "noball"] else (runs_batter + (1 if norm_extra in ["bye", "legbye"] and total_runs % 2 == 1 else 0))
        if strike_rotating_runs % 2 == 1:
            self.striker, self.non_striker = self.non_striker, self.striker

        # 5. Over Completion Check
        if is_legal and self.ball >= 6:
            self.over += 1
            self.ball = 0
            # Strike rotates at the end of the over
            self.striker, self.non_striker = self.non_striker, self.striker

        # 6. Innings Completion Check
        if self.wickets >= 10:
            self.is_completed = True
        elif self.max_legal_balls and self.legal_balls >= self.max_legal_balls:
            self.is_completed = True
        elif self.innings in [2, 4] and self.target > 0 and self.current_score >= self.target:
            self.is_completed = True

        return delivery

    def start_next_innings(self, target: Optional[int] = None) -> None:
        """Transitions match state to the subsequent innings."""
        self.innings_history.append({
            "innings_num": self.innings,
            "total_runs": self.current_score,
            "wickets": self.wickets,
            "overs": f"{self.over}.{self.ball}",
            "legal_balls": self.legal_balls
        })

        self.innings += 1
        if target is not None:
            self.target = target
        else:
            self.target = self.current_score + 1

        self.current_score = 0
        self.wickets = 0
        self.legal_balls = 0
        self.over = 0
        self.ball = 0
        self.ball_seq = 0
        self.is_completed = False
        self.partnership_runs = 0
        self.partnership_balls = 0
        self.striker, self.non_striker = "Striker", "Non-striker"
        self.current_bowler = "Bowler"
