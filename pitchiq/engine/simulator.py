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
PRIORS_JSON = os.path.join(SAVED_DIR, "player_priors.json")

class PitchIQSimulator:
    def __init__(self):
        self.model = None
        self.feature_cols = []
        self.venue_par = {}
        self.global_par = 165.0
        self.encoders = {
            "batter_hand": {"LHB": 0, "RHB": 1},
            "bowler_type": {"Pace": 0, "Right-arm Pace": 1},
            "phase": {"death": 0, "middle": 1, "powerplay": 2},
        }
        self.batter_defaults = {"sr": 128.0, "dot_pct": 0.35, "boundary_pct": 0.16, "out_pct": 0.05}
        self.bowler_defaults = {"econ": 8.0, "dot_pct": 0.35, "boundary_pct": 0.16, "wkt_pct": 0.048}
        self.batter_priors = {}
        self.bowler_priors = {}
        self.baseline_probs = np.array([0.30, 0.37, 0.06, 0.005, 0.11, 1e-6, 0.05, 0.05, 0.054])
        self.load_model()

    def load_model(self):
        if os.path.exists(MODEL_TXT):
            try:
                self.model = lgb.Booster(model_file=MODEL_TXT)
                if os.path.exists(META_JSON):
                    with open(META_JSON, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        self.feature_cols = meta.get("feature_cols", [])
                        self.venue_par = meta.get("venue_par", {})
                        self.global_par = meta.get("global_par", 165.0)
                        if meta.get("encoders"):
                            self.encoders = meta["encoders"]
                        if meta.get("batter_defaults"):
                            self.batter_defaults = meta["batter_defaults"]
                        if meta.get("bowler_defaults"):
                            self.bowler_defaults = meta["bowler_defaults"]
                        bp = meta.get("baseline_probs")
                        if bp:
                            self.baseline_probs = np.array(bp)
                if os.path.exists(PRIORS_JSON):
                    with open(PRIORS_JSON, "r", encoding="utf-8") as f:
                        priors = json.load(f)
                        self.batter_priors = priors.get("batters", {})
                        self.bowler_priors = priors.get("bowlers", {})
            except Exception as e:
                print(f"Warning loading LightGBM native model: {e}")

    def get_ball_outcome_probs(self, state: dict) -> np.ndarray:
        """
        Predict outcome probabilities for the current ball using the trained LightGBM model.
        Returns array of length 9: [dot, 1, 2, 3, 4, 5, 6, wicket, extra].
        """
        if self.model is None:
            return self.baseline_probs

        over = state.get("over", 0)
        phase_str = state.get("phase") or ("powerplay" if over < 6 else ("middle" if over < 15 else "death"))
        phase_enc = self.encoders.get("phase", {}).get(str(phase_str).lower(), -1)
        hand_enc = self.encoders.get("batter_hand", {}).get(str(state.get("batter_hand", "RHB")), -1)
        bowler_type_raw = str(state.get("bowler_type", "Right-arm Pace"))
        btype_map = self.encoders.get("bowler_type", {})
        bowler_type_enc = btype_map.get(bowler_type_raw, btype_map.get("Pace" if "Pace" in bowler_type_raw else "", -1))

        bat_p = self.batter_priors.get(state.get("batter", ""), self.batter_defaults)
        bowl_p = self.bowler_priors.get(state.get("bowler", ""), self.bowler_defaults)

        features = [
            state.get("innings", 1),
            over,
            state.get("ball", 1),
            phase_enc,
            state.get("current_score", 0),
            state.get("wickets", 0),
            state.get("balls_remaining", 120),
            state.get("crr", 0.0),
            state.get("target", 0),
            state.get("runs_needed", 0),
            state.get("rrr", 0.0),
            hand_enc,
            bowler_type_enc,
            self.venue_par.get(state.get("venue"), self.global_par),
            bat_p.get("sr", self.batter_defaults["sr"]),
            bat_p.get("dot_pct", self.batter_defaults["dot_pct"]),
            bat_p.get("boundary_pct", self.batter_defaults["boundary_pct"]),
            bat_p.get("out_pct", self.batter_defaults["out_pct"]),
            bowl_p.get("econ", self.bowler_defaults["econ"]),
            bowl_p.get("dot_pct", self.bowler_defaults["dot_pct"]),
            bowl_p.get("boundary_pct", self.bowler_defaults["boundary_pct"]),
            bowl_p.get("wkt_pct", self.bowler_defaults["wkt_pct"]),
        ]
        n_expected = self.model.num_feature()
        X = np.array([features[:n_expected]], dtype=float)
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

    def simulate_test_match(self, state: dict, n_sims: int = 3000) -> dict:
        """
        Multi-day session-state simulation for Test cricket.
        Estimates Win, Draw, and Loss probabilities and projected innings total.
        """
        day = state.get("day", 1)
        session = state.get("session", 1)
        innings = state.get("innings", 1)
        current_score = state.get("current_score", 0)
        wickets = state.get("wickets", 0)
        target = state.get("target", 0)

        # Remaining overs in match (approx 90 overs/day, 30 overs/session)
        sessions_left = max(1, (5 - day) * 3 + (4 - session))
        overs_left = sessions_left * 30
        balls_left = overs_left * 6

        # Average test run rate per ball: ~0.53 (3.2 runs per over)
        # Average wicket probability per ball: ~0.031 (approx 32 balls per wicket)
        remaining_wickets = max(1, 10 - wickets)

        # Vectorized simulation
        sim_wickets_left = np.random.geometric(p=0.031, size=(n_sims, remaining_wickets))
        balls_to_all_out = np.sum(sim_wickets_left, axis=1)

        sim_balls_batted = np.minimum(balls_left, balls_to_all_out)
        runs_per_ball = np.random.normal(loc=0.53, scale=0.15, size=n_sims)
        runs_per_ball = np.clip(runs_per_ball, 0.25, 0.95)

        added_runs = np.round(sim_balls_batted * runs_per_ball).astype(int)
        projected_totals = current_score + added_runs

        if innings == 4 and target > 0:
            p_win = float(np.mean(projected_totals >= target))
            all_out = balls_to_all_out < balls_left
            p_loss = float(np.mean((projected_totals < target) & all_out))
            p_draw = max(0.0, 1.0 - p_win - p_loss)
        else:
            p_draw = min(0.65, max(0.05, (sessions_left / 15.0) * 0.45))
            rem = 1.0 - p_draw
            p_win = round(rem * 0.55, 3)
            p_loss = round(rem * 0.45, 3)
            p_draw = round(p_draw, 3)

        return {
            "format": "TEST",
            "day": day,
            "session": session,
            "projected_innings_score": int(np.median(projected_totals)),
            "win_probability": round(p_win, 3),
            "draw_probability": round(p_draw, 3),
            "loss_probability": round(p_loss, 3),
            "p10": int(np.percentile(projected_totals, 10)),
            "p50": int(np.median(projected_totals)),
            "p90": int(np.percentile(projected_totals, 90)),
            "simulations": n_sims
        }

    def predict_top_scorer(
        self,
        batters: list,
        format: str = "T20",
        venue: str = "Wankhede Stadium",
        n_sims: int = 5000
    ) -> list:
        """
        Simulates individual batter run distributions to calculate top-scorer probability,
        P(50+), P(100+), and expected scores.
        """
        if not batters:
            return []

        sim_scores_matrix = []
        batter_names = []

        for idx, b in enumerate(batters):
            name = b.get("name", f"Batter {idx+1}")
            batter_names.append(name)
            pos = b.get("position", idx + 1)
            recent_avg = float(b.get("average", 28.0) or 28.0)
            recent_sr = float(b.get("strike_rate", 132.0) or 132.0)

            # Batting position decay in limited overs
            if format.upper() == "T20":
                exp_balls = max(5, int(35 * np.exp(-0.25 * (pos - 1))))
            elif format.upper() == "ODI":
                exp_balls = max(10, int(65 * np.exp(-0.20 * (pos - 1))))
            else: # TEST
                exp_balls = max(15, int(90 * np.exp(-0.15 * (pos - 1))))

            alpha = max(1.2, recent_avg / 12.0)
            beta = recent_avg / alpha
            sim_runs = np.random.gamma(shape=alpha, scale=beta, size=n_sims)
            max_possible = int(exp_balls * (recent_sr / 100.0) * 1.8)
            sim_runs = np.clip(np.round(sim_runs), 0, max(25, max_possible)).astype(int)
            sim_scores_matrix.append(sim_runs)

        sim_scores_arr = np.array(sim_scores_matrix)

        top_scorer_indices = np.argmax(sim_scores_arr, axis=0)
        top_counts = np.bincount(top_scorer_indices, minlength=len(batters))

        results = []
        for i, b in enumerate(batters):
            runs = sim_scores_arr[i]
            p_top = round(float(top_counts[i] / n_sims) * 100, 1)
            p_50 = round(float(np.mean(runs >= 50)) * 100, 1)
            p_100 = round(float(np.mean(runs >= 100)) * 100, 1)
            p_duck = round(float(np.mean(runs == 0)) * 100, 1)

            results.append({
                "batter": batter_names[i],
                "batting_position": b.get("position", i + 1),
                "p_top_scorer_pct": p_top,
                "p_50_plus_pct": p_50,
                "p_100_plus_pct": p_100,
                "p_duck_pct": p_duck,
                "projected_runs_p10": int(np.percentile(runs, 10)),
                "projected_runs_p50": int(np.percentile(runs, 50)),
                "projected_runs_p90": int(np.percentile(runs, 90)),
                "expected_mean_runs": round(float(np.mean(runs)), 1)
            })

        results.sort(key=lambda x: x["p_top_scorer_pct"], reverse=True)
        return results

# Global simulator instance
simulator = PitchIQSimulator()
