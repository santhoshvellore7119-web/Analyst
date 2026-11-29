"""
PitchIQ Monte Carlo Simulation Engine
Simulates 10,000 forward game trajectories per ball to calculate calibrated win probabilities,
innings score distributions (p10, p50, p90), and pressure indices.
"""

import os
import json
import numpy as np
import lightgbm as lgb

SAVED_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "saved")
MODEL_TXT = os.path.join(SAVED_DIR, "ball_outcome_model.txt")
META_JSON = os.path.join(SAVED_DIR, "model_meta.json")

class PitchIQSimulator:
    def __init__(self):
        self.model = None
        self.feature_cols = []
        self.venue_par = {}
        self.global_par = 165.0
        self.baseline_probs = np.array([0.35, 0.35, 0.08, 0.01, 0.12, 0.05, 0.04, 0.00])
        self.load_model()

    def load_model(self):
        if os.path.exists(MODEL_TXT):
            try:
                self.model = lgb.Booster(model_file=MODEL_TXT)
                if os.path.exists(META_JSON):
                    with open(META_JSON, "r") as f:
                        meta = json.load(f)
                        self.feature_cols = meta.get("feature_cols", [])
                        self.venue_par = meta.get("venue_par", {})
                        self.global_par = meta.get("global_par", 165.0)
                        bp = meta.get("baseline_probs")
                        if bp:
                            self.baseline_probs = np.array(bp)
            except Exception as e:
                print(f"Warning loading LightGBM native model: {e}")

    def get_ball_outcome_probs(self, state: dict) -> np.ndarray:
        """
        Predict outcome probabilities for the current ball using the trained LightGBM model.
        Returns array of length 9: [dot, 1, 2, 3, 4, 5, 6, wicket, extra].
        """
        if self.model is None:
            return self.baseline_probs

        features = [
            state.get("innings", 1),
            state.get("over", 0),
            state.get("ball", 1),
            1 if state.get("over", 0) < 6 else (2 if state.get("over", 0) < 15 else 0), # phase_enc
            state.get("current_score", 0),
            state.get("wickets", 0),
            state.get("balls_remaining", 120),
            state.get("crr", 0.0),
            state.get("target", 0),
            state.get("runs_needed", 0),
            state.get("rrr", 0.0),
            0 if state.get("batter_hand", "RHB") == "LHB" else 1, # batter_hand_enc
            1 if "Pace" in state.get("bowler_type", "Pace") else 0, # bowler_type_enc
            self.venue_par.get(state.get("venue"), self.global_par)
        ]
        X = np.array([features])
        probs = self.model.predict(X)[0]
        return probs

    def simulate_innings(self, state: dict, n_sims: int = 5000) -> dict:
        """
        Vectorized Monte Carlo simulation of remaining deliveries in the innings.
        Returns final score distribution (p10, p50, p90, mean, std) and win probability.
        """
        innings = state.get("innings", 1)
        current_score = state.get("current_score", 0)
        wickets = state.get("wickets", 0)
        balls_remaining = max(0, state.get("balls_remaining", 120))
        target = state.get("target", 0)
        venue = state.get("venue", "")
        par = self.venue_par.get(venue, self.global_par)

        if balls_remaining == 0 or wickets >= 10:
            final_scores = np.full(n_sims, current_score)
            win_p = 1.0 if (innings == 2 and current_score >= target) else (0.0 if innings == 2 else 0.5)
            return {
                "projected_score": current_score,
                "p10": current_score,
                "p50": current_score,
                "p90": current_score,
                "win_probability": win_p,
                "simulations": n_sims
            }

        # Base ball outcome probabilities
        probs = self.get_ball_outcome_probs(state)
        # Outcome mapping:
        # idx 0: dot (0), 1: 1 run, 2: 2 runs, 3: 3 runs, 4: 4 runs, 6: 6 runs, 7: wicket (0 runs), 8: extra (1 run)
        runs_map = np.array([0, 1, 2, 3, 4, 0, 6, 0, 1])
        wicket_map = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0])

        # Normalize probs
        probs = probs / np.sum(probs)

        # Dynamic phase acceleration adjustment factor
        # Death overs have higher boundary probability and higher wicket risk
        is_death = 1 if balls_remaining <= 30 else 0
        if is_death:
            probs[4] *= 1.35 # more 4s
            probs[6] *= 1.45 # more 6s
            probs[7] *= 1.25 # more wickets
            probs[0] *= 0.80 # fewer dots
            probs = probs / np.sum(probs)

        # Draw random outcomes for n_sims x balls_remaining
        # Using vectorized multinomial sampling
        sim_outcomes = np.random.choice(len(probs), size=(n_sims, balls_remaining), p=probs)

        # Compute runs and wickets accumulated
        runs_matrix = runs_map[sim_outcomes]
        wickets_matrix = wicket_map[sim_outcomes]

        # Cumulative wickets per simulation
        cum_wickets = np.cumsum(wickets_matrix, axis=1) + wickets

        # If 10 wickets are lost, subsequent balls contribute 0 runs
        valid_ball_mask = (cum_wickets <= 10)
        valid_runs = runs_matrix * valid_ball_mask

        sim_added_runs = np.sum(valid_runs, axis=1)
        sim_final_scores = current_score + sim_added_runs

        p10 = int(np.percentile(sim_final_scores, 10))
        p50 = int(np.percentile(sim_final_scores, 50))
        p90 = int(np.percentile(sim_final_scores, 90))
        mean_score = round(float(np.mean(sim_final_scores)), 1)

        # Win probability calculation
        if innings == 2:
            # Chasing target
            wins = np.sum(sim_final_scores >= target)
            win_p = round(float(wins / n_sims), 3)
        else:
            # 1st Innings: Win probability based on simulated score vs venue par distribution
            # Historical T20 defense distribution has standard deviation of ~18 runs around par
            z_scores = (sim_final_scores - par) / 18.0
            # Logistic sigmoid of z_scores
            win_probs_per_sim = 1.0 / (1.0 + np.exp(-1.4 * z_scores))
            win_p = round(float(np.mean(win_probs_per_sim)), 3)

        # Pressure index: (0 to 100) based on required run rate and balls remaining
        pressure = 50.0
        if innings == 2 and balls_remaining > 0:
            rrr = (max(0, target - current_score) / (balls_remaining / 6.0))
            wickets_penalty = wickets * 3.5
            pressure = min(100.0, max(0.0, (rrr - 6.0) * 8.0 + wickets_penalty))
        else:
            crr = current_score / max(1.0, (120 - balls_remaining) / 6.0)
            pressure = min(100.0, max(0.0, (8.5 - crr) * 6.0 + wickets * 4.0))

        return {
            "projected_score": int(p50),
            "mean_score": mean_score,
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "win_probability": win_p,
            "pressure_index": round(pressure, 1),
            "simulations": n_sims
        }

# Global simulator instance
simulator = PitchIQSimulator()
