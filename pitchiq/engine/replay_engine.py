"""
PitchIQ Live Match Replay & State Engine
Provides ball-by-ball live match streaming, state management, and real-time inference orchestration.
"""

import os
import duckdb
import pandas as pd
from typing import Dict, Any, List, Optional
from pitchiq.engine.simulator import simulator
from pitchiq.engine.ball_tracking import ball_tracker
from pitchiq.engine.field_optimizer import field_optimizer
from pitchiq.data.database import has_historical_dataset

DUCKDB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pitchiq.duckdb")

class MatchReplayEngine:
    def __init__(self):
        self.active_match_id = None
        self.deliveries: List[Dict[str, Any]] = []
        self.current_ball_index = 0
        self.match_info = {}
        self.is_playing = False

    def load_match(self, match_id: str) -> bool:
        """Loads all deliveries and metadata for a specific match from DuckDB."""
        if not has_historical_dataset(DUCKDB_PATH):
            return False
        try:
            con = duckdb.connect(DUCKDB_PATH, read_only=True)
            m_df = con.execute("SELECT * FROM matches WHERE match_id = ?", [match_id]).df()
            d_df = con.execute("SELECT * FROM deliveries WHERE match_id = ? ORDER BY innings ASC, over ASC, ball ASC", [match_id]).df()
            con.close()

            if m_df.empty or d_df.empty:
                return False

            self.active_match_id = match_id
            self.match_info = m_df.to_dict(orient="records")[0]
            self.deliveries = d_df.to_dict(orient="records")
            self.current_ball_index = 0
            self.is_playing = False
            return True
        except Exception as e:
            print(f"Error loading match {match_id}: {e}")
            return False

    def get_available_matches(self, limit: int = 15) -> List[Dict[str, Any]]:
        """Returns list of popular/recent IPL matches available for replay."""
        if not has_historical_dataset(DUCKDB_PATH):
            return []
        try:
            con = duckdb.connect(DUCKDB_PATH, read_only=True)
            res = con.execute("""
                SELECT match_id, season, date, venue, team1, team2, toss_winner, winner, target_score
                FROM matches
                ORDER BY season DESC, date DESC
                LIMIT ?
            """, [limit]).df()
            con.close()
            return res.to_dict(orient="records")
        except Exception as e:
            print(f"Error getting matches: {e}")
            return []

    def step_next_ball(self) -> Optional[Dict[str, Any]]:
        """Advances to the next delivery and computes live model predictions & tracking."""
        if not self.deliveries or self.current_ball_index >= len(self.deliveries):
            return None

        deliv = self.deliveries[self.current_ball_index]
        self.current_ball_index += 1

        # Current match situation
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
            "venue": self.match_info.get("venue", "")
        }

        # 1. Run Monte Carlo Simulation
        sim_res = simulator.simulate_innings(situation, n_sims=3000)

        # 2. Next-ball outcome probabilities from LightGBM
        outcome_probs = simulator.get_ball_outcome_probs(situation)
        prob_labels = ["Dot", "1 Run", "2 Runs", "3 Runs", "4 Runs", "5 Runs", "6 Runs", "Wicket", "Extra"]
        probs_dict = {
            label: round(float(prob), 4)
            for label, prob in zip(prob_labels, outcome_probs)
        }

        # 3. Ball Tracking simulation for this delivery
        is_spin = "Spin" in situation["bowler_type"]
        speed = 88.0 if is_spin else 138.5
        swing = 0.4 if is_spin else 0.9
        turn = 2.2 if "Leg" in situation["bowler_type"] else (-2.5 if is_spin else 0.0)
        
        # Pitching location based on delivery type
        py = 15.6 if not is_spin else 16.4
        tracking = ball_tracker.simulate_delivery(
            speed_kmh=speed,
            swing_accel=swing,
            spin_turn_deg=turn,
            pitch_y=py
        )

        # 4. Field setting analysis
        field_state = field_optimizer.optimize_field(
            current_fielders=field_optimizer.detect_gaps([]),
            phase=deliv.get("phase", "middle"),
            batter_hand=situation["batter_hand"],
            bowler_type=situation["bowler_type"]
        )

        return {
            "match_id": self.active_match_id,
            "ball_index": self.current_ball_index,
            "total_balls": len(self.deliveries),
            "delivery": deliv,
            "match_info": self.match_info,
            "simulation": sim_res,
            "next_ball_probabilities": probs_dict,
            "ball_tracking": tracking,
            "field_analysis": field_state
        }

    def reset(self):
        self.current_ball_index = 0
        self.is_playing = False

# Global instance
replay_engine = MatchReplayEngine()
