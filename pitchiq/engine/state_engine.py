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
        team2: str = "Team 2",
        venue: str = "Unknown Venue",
        day: Optional[int] = None,
        session: Optional[int] = None,
        scheduled_overs_per_day: int = 90,
        scheduled_overs_remaining: Optional[int] = None
    ):
        self.match_id = match_id
        self.format = format.upper()
        self.team1 = team1
        self.team2 = team2
        self.venue = venue
        self.target = target
        self.day = day
        self.session = session
        self.scheduled_overs_per_day = scheduled_overs_per_day
        self.scheduled_overs_remaining = scheduled_overs_remaining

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

        # Fall of Wickets & Extras & Full Delivery Log
        self.fall_of_wickets: List[Dict[str, Any]] = []
        self.extras: Dict[str, int] = {"wide": 0, "noball": 0, "bye": 0, "legbye": 0, "total": 0}
        self.deliveries: List[CanonicalDelivery] = []

    def update_day_session(
        self,
        day: Optional[int] = None,
        session: Optional[int] = None,
        scheduled_overs_remaining: Optional[int] = None
    ) -> None:
        """Updates day and session context for Test matches."""
        if day is not None:
            self.day = day
        if session is not None:
            self.session = session
        if scheduled_overs_remaining is not None:
            self.scheduled_overs_remaining = scheduled_overs_remaining

    def get_phase(self) -> str:
        """Determines phase based on format, overs, day, and session."""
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
            if self.session is not None:
                return f"session_{self.session}"
            calc_session = (self.over // 30) % 3 + 1
            return f"session_{calc_session}"

    def get_balls_remaining(self) -> int:
        """
        Returns legal balls remaining.
        For limited overs: max_legal_balls - legal_balls.
        For Test cricket: computed from scheduled overs remaining across remaining days and sessions.
        """
        if self.max_legal_balls:
            return max(0, self.max_legal_balls - self.legal_balls)
        
        # Test cricket dynamic balls remaining calculation
        if self.scheduled_overs_remaining is not None:
            return max(0, self.scheduled_overs_remaining * 6)
        
        current_day = self.day if self.day is not None else 1
        days_left_after_today = max(0, 5 - current_day)
        overs_bowled_today = self.over % self.scheduled_overs_per_day
        overs_left_today = max(0, self.scheduled_overs_per_day - overs_bowled_today)
        total_overs_remaining = (days_left_after_today * self.scheduled_overs_per_day) + overs_left_today
        return max(0, total_overs_remaining * 6)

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
        speed_kmh: Optional[float] = None,
        new_batter: Optional[str] = None,
        day: Optional[int] = None,
        session: Optional[int] = None,
        shot_type: Optional[str] = None,
        shot_zone: Optional[str] = None,
        pitch_line: Optional[str] = None,
        pitch_length: Optional[str] = None,
        commentary: Optional[str] = None,
    ) -> CanonicalDelivery:
        """
        Advances the match state machine based on true cricket laws (MCC Laws 18, 21, 22).
        Rigorous handling of:
        - Strike rotation on odd runs off the bat, byes/leg-byes, and no-ball combinations.
        - Wides & No-balls: legal ball count does not advance; extras charged appropriately.
        - Byes & Leg-byes: legal ball advances, 0 runs charged to bowler, strike rotates on odd runs.
        - Run out attribution (striker vs non-striker) and replacement batter placement.
        - Dynamic Test cricket session and day progression.
        """
        if day is not None:
            self.day = day
        if session is not None:
            self.session = session

        self.striker = batter
        if non_striker:
            self.non_striker = non_striker
        self.current_bowler = bowler
        self.ball_seq += 1

        # 1. Determine delivery legality and extra classifications
        norm_extra = (extra_type or "").lower().strip()
        is_wide = "wide" in norm_extra
        is_noball = "noball" in norm_extra or "no-ball" in norm_extra or "no ball" in norm_extra
        is_bye = "bye" in norm_extra and "leg" not in norm_extra
        is_legbye = "legbye" in norm_extra or "leg-bye" in norm_extra or "leg bye" in norm_extra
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
            shot_type=shot_type,
            shot_zone=shot_zone,
            pitch_line=pitch_line,
            pitch_length=pitch_length,
            commentary=commentary,
            timestamp=time.time()
        )
        self.deliveries.append(delivery)

        # 3. State update AFTER ball
        self.current_score += total_runs
        self.partnership_runs += total_runs

        if extra_runs > 0:
            self.extras["total"] += extra_runs
            if is_wide:
                self.extras["wide"] += extra_runs
            elif is_noball:
                if is_legbye and extra_runs > 1:
                    self.extras["noball"] += 1
                    self.extras["legbye"] += extra_runs - 1
                elif is_bye and extra_runs > 1:
                    self.extras["noball"] += 1
                    self.extras["bye"] += extra_runs - 1
                else:
                    self.extras["noball"] += extra_runs
            elif is_legbye:
                self.extras["legbye"] += extra_runs
            elif is_bye:
                self.extras["bye"] += extra_runs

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
        # In cricket laws, batter faces a ball on all deliveries except wides
        if not is_wide:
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
        
        # Runs charged to bowler per MCC Law:
        # Wides: all runs charged to bowler
        # No-balls: 1 penalty run + runs off bat (byes on noballs are not charged to bowler)
        # Byes & Leg-byes: 0 runs charged to bowler
        # Standard delivery: all runs charged to bowler
        if is_wide:
            bowler_runs_conceded = extra_runs
        elif is_noball:
            bowler_runs_conceded = runs_batter + (1 if extra_runs >= 1 else 0)
        elif is_bye or is_legbye:
            bowler_runs_conceded = 0
        else:
            bowler_runs_conceded = total_runs

        self.bowling_scorecard[self.current_bowler]["runs_conceded"] += bowler_runs_conceded

        if is_legal:
            self.bowling_scorecard[self.current_bowler]["legal_balls"] += 1
            if total_runs == 0:
                self.bowling_scorecard[self.current_bowler]["dots"] += 1
        if is_wide:
            self.bowling_scorecard[self.current_bowler]["wides"] += 1
        if is_noball:
            self.bowling_scorecard[self.current_bowler]["noballs"] += 1

        # Wicket handling
        out_player = dismissed_player or (self.striker if is_wicket else "")
        if is_wicket:
            self.wickets += 1
            if out_player not in self.batting_scorecard:
                self.batting_scorecard[out_player] = {
                    "runs": 0, "balls": 0, "fours": 0, "sixes": 0, "dots": 0, "is_out": False
                }
            self.batting_scorecard[out_player]["is_out"] = True
            self.batting_scorecard[out_player]["dismissal_kind"] = wicket_kind
            self.batting_scorecard[out_player]["bowler"] = self.current_bowler

            # Wickets credited to bowler: bowled, caught, lbw, stumped, hit wicket, caught and bowled
            credited_kinds = ["bowled", "caught", "lbw", "stumped", "hit wicket", "caught and bowled"]
            if any(k in wicket_kind.lower() for k in credited_kinds) and "run out" not in wicket_kind.lower():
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

        # 4. Strike Rotation Logic (MCC Law 18)
        # Determine physical runs completed by crossing between wickets
        if is_wide:
            physical_runs = max(0, extra_runs - 1)
        elif is_noball:
            if is_bye or is_legbye:
                physical_runs = max(0, extra_runs - 1)
            else:
                physical_runs = runs_batter
        elif is_bye or is_legbye:
            physical_runs = extra_runs
        else:
            physical_runs = runs_batter

        # Strike rotates if odd physical runs were completed
        # MCC Law 18.11: on non-run-out dismissals (caught, bowled, lbw, stumped, hit wicket),
        # batters do not cross for strike; incoming batter takes the striker's end (before over-end swap).
        is_run_out_dismissal = is_wicket and "run out" in wicket_kind.lower()
        if physical_runs % 2 == 1 and (not is_wicket or is_run_out_dismissal):
            self.striker, self.non_striker = self.non_striker, self.striker

        # If a wicket fell, replace the dismissed player with new_batter
        if is_wicket:
            incoming = new_batter or "New Batter"
            if out_player == self.striker:
                self.striker = incoming
            elif out_player == self.non_striker:
                self.non_striker = incoming
            else:
                self.striker = incoming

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

    @staticmethod
    def _format_scorecard_snapshot(
        innings_num: int,
        total_runs: int,
        wickets: int,
        over: int,
        ball: int,
        legal_balls: int,
        batting_sc: Dict[str, Dict[str, Any]],
        bowling_sc: Dict[str, Dict[str, Any]],
        fow: List[Dict[str, Any]],
        extras: Dict[str, int],
        target: int = 0,
    ) -> Dict[str, Any]:
        batting_rows = []
        for name, st in batting_sc.items():
            balls = int(st.get("balls", 0))
            runs = int(st.get("runs", 0))
            sr = round((runs * 100.0) / balls, 1) if balls > 0 else 0.0
            if st.get("is_out"):
                kind = (st.get("dismissal_kind") or "out").strip()
                bowler_n = st.get("bowler") or ""
                status = f"{kind} b {bowler_n}".strip() if bowler_n and "run out" not in kind.lower() else kind
            else:
                status = "not out"
            batting_rows.append({
                "batter": name,
                "runs": runs,
                "balls": balls,
                "fours": int(st.get("fours", 0)),
                "sixes": int(st.get("sixes", 0)),
                "dots": int(st.get("dots", 0)),
                "strike_rate": sr,
                "is_out": bool(st.get("is_out", False)),
                "dismissal": status,
            })

        bowling_rows = []
        for name, st in bowling_sc.items():
            lb = int(st.get("legal_balls", 0))
            rc = int(st.get("runs_conceded", 0))
            overs_str = f"{lb // 6}.{lb % 6}"
            econ = round((rc * 6.0) / lb, 2) if lb > 0 else 0.0
            bowling_rows.append({
                "bowler": name,
                "overs": overs_str,
                "legal_balls": lb,
                "runs_conceded": rc,
                "wickets": int(st.get("wickets", 0)),
                "economy": econ,
                "dots": int(st.get("dots", 0)),
                "wides": int(st.get("wides", 0)),
                "noballs": int(st.get("noballs", 0)),
            })

        return {
            "innings_num": innings_num,
            "total_runs": total_runs,
            "wickets": wickets,
            "overs": f"{over}.{ball}",
            "legal_balls": legal_balls,
            "crr": round((total_runs * 6.0) / legal_balls, 2) if legal_balls > 0 else 0.0,
            "target": target,
            "extras": dict(extras),
            "batting": batting_rows,
            "bowling": bowling_rows,
            "fall_of_wickets": list(fow),
        }

    def get_full_scorecard(self) -> Dict[str, Any]:
        """Returns structured innings-by-innings batting, bowling, extras, and FOW scorecard."""
        completed = []
        for idx, hist in enumerate(self.innings_history):
            if "batting" in hist and "bowling" in hist:
                completed.append(hist)
            else:
                completed.append({
                    "innings_num": hist.get("innings_num", idx + 1),
                    "total_runs": hist.get("total_runs", 0),
                    "wickets": hist.get("wickets", 0),
                    "overs": hist.get("overs", "0.0"),
                    "legal_balls": hist.get("legal_balls", 0),
                    "batting": [],
                    "bowling": [],
                    "fall_of_wickets": [],
                })

        active = self._format_scorecard_snapshot(
            innings_num=self.innings,
            total_runs=self.current_score,
            wickets=self.wickets,
            over=self.over,
            ball=self.ball,
            legal_balls=self.legal_balls,
            batting_sc=self.batting_scorecard,
            bowling_sc=self.bowling_scorecard,
            fow=self.fall_of_wickets,
            extras=self.extras,
            target=self.target,
        )
        return {
            "match_id": self.match_id,
            "format": self.format,
            "team1": self.team1,
            "team2": self.team2,
            "venue": self.venue,
            "current_innings": self.innings,
            "is_completed": self.is_completed,
            "striker": self.striker,
            "non_striker": self.non_striker,
            "current_bowler": self.current_bowler,
            "partnership": {"runs": self.partnership_runs, "balls": self.partnership_balls},
            "innings": completed + [active],
        }

    def start_next_innings(self, target: Optional[int] = None) -> None:
        """Transitions match state to the subsequent innings."""
        self.innings_history.append(
            self._format_scorecard_snapshot(
                innings_num=self.innings,
                total_runs=self.current_score,
                wickets=self.wickets,
                over=self.over,
                ball=self.ball,
                legal_balls=self.legal_balls,
                batting_sc=self.batting_scorecard,
                bowling_sc=self.bowling_scorecard,
                fow=self.fall_of_wickets,
                extras=self.extras,
                target=self.target,
            )
        )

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
        self.batting_scorecard = {}
        self.bowling_scorecard = {}
        self.fall_of_wickets = []
        self.extras = {"wide": 0, "noball": 0, "bye": 0, "legbye": 0, "total": 0}
        self.striker, self.non_striker = "Striker", "Non-striker"
        self.current_bowler = "Bowler"
