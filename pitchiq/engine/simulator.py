"""
PitchIQ Monte Carlo Simulation Engine
Simulates 10,000 forward game trajectories per ball to calculate calibrated win probabilities,
innings score distributions (p10, p50, p90), and pressure indices.
"""

import os
import json
from typing import Optional, List, Dict, Any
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

    def _batter_skill_multipliers(self, batter_name: str, avg_hint: Optional[float] = None, sr_hint: Optional[float] = None) -> tuple:
        """Returns (scoring_mult, wicket_mult) relative to league prior for coupled simulations."""
        p = self.batter_priors.get(batter_name, {})
        sr = sr_hint if sr_hint is not None else p.get("sr", self.batter_defaults["sr"])
        out_pct = p.get("out_pct", self.batter_defaults["out_pct"])
        if avg_hint is not None and avg_hint > 0 and sr > 0:
            # Expected dismissal rate per ball ~= sr / (avg * 100)
            out_pct = min(0.18, max(0.015, (sr / 100.0) / avg_hint))
        sr_mult = float(np.clip(sr / max(80.0, self.batter_defaults["sr"]), 0.65, 1.45))
        wkt_mult = float(np.clip(out_pct / max(0.02, self.batter_defaults["out_pct"]), 0.60, 1.80))
        return sr_mult, wkt_mult

    def simulate_innings(
        self,
        state: dict,
        n_sims: int = 5000,
        seed: Optional[int] = None,
        lineup: Optional[List[Dict[str, Any]]] = None,
    ) -> dict:
        """
        Coupled vectorized ball-by-ball Monte Carlo innings simulator.
        Advances score, wickets, overs, phase acceleration, strike rotation,
        and batter lineup substitutions across the exact same N paths so win probability,
        projected score percentiles, top-scorer odds, and milestone odds are mutually consistent.
        """
        rng = np.random.default_rng(seed)
        innings = int(state.get("innings", 1))
        current_score = int(state.get("current_score", 0))
        wickets = int(state.get("wickets", 0))
        balls_remaining = max(0, int(state.get("balls_remaining", 120)))
        target = int(state.get("target", 0))
        venue = state.get("venue", "")
        par = self.venue_par.get(venue, self.global_par)
        fmt = str(state.get("format", "T20")).upper()
        max_balls = 300 if fmt == "ODI" else 120
        start_legal_ball = max(0, max_balls - balls_remaining)

        # Already finished state (target reached, all out, or no balls left)
        if innings == 2 and target > 0 and current_score >= target:
            return {
                "projected_score": current_score,
                "mean_score": float(current_score),
                "p10": current_score,
                "p50": current_score,
                "p90": current_score,
                "win_probability": 1.0,
                "win_prob_interval_80": [1.0, 1.0],
                "pressure_index": 0.0,
                "simulations": n_sims,
                "drivers": ["Target already achieved"],
            }

        if balls_remaining == 0 or wickets >= 10:
            win_p = 1.0 if (innings == 2 and target > 0 and current_score >= target) else (0.0 if innings == 2 else round(float(1.0 / (1.0 + np.exp(-1.4 * ((current_score - par) / 18.0)))), 3))
            return {
                "projected_score": current_score,
                "mean_score": float(current_score),
                "p10": current_score,
                "p50": current_score,
                "p90": current_score,
                "win_probability": win_p,
                "win_prob_interval_80": [win_p, win_p],
                "pressure_index": 100.0 if (innings == 2 and win_p == 0.0) else 50.0,
                "simulations": n_sims,
                "drivers": ["Innings complete" if balls_remaining == 0 else "All out"],
            }

        base_probs = self.get_ball_outcome_probs(state).astype(np.float64)
        base_probs = np.maximum(base_probs, 1e-9)
        base_probs = base_probs / base_probs.sum()

        # Prepare coupled batting lineup multipliers
        if not lineup:
            striker_name = state.get("batter", "Striker")
            non_striker_name = state.get("non_striker", "Non-Striker")
            lineup_specs = [{"name": striker_name}, {"name": non_striker_name}] + [
                {"name": f"Batter {i}", "average": max(10.0, 26.0 - i * 1.8), "strike_rate": max(95.0, 130.0 - i * 3.0)}
                for i in range(3, 12)
            ]
        else:
            lineup_specs = list(lineup)
            while len(lineup_specs) < 11:
                idx_fill = len(lineup_specs) + 1
                lineup_specs.append({"name": f"Batter {idx_fill}", "average": 14.0, "strike_rate": 105.0})

        n_batters = len(lineup_specs)
        sr_mults = np.ones(n_batters, dtype=np.float64)
        wkt_mults = np.ones(n_batters, dtype=np.float64)
        for idx_b, b_spec in enumerate(lineup_specs):
            avg_h = float(b_spec["average"]) if b_spec.get("average") is not None else None
            sr_h = float(b_spec["strike_rate"]) if b_spec.get("strike_rate") is not None else None
            s_m, w_m = self._batter_skill_multipliers(b_spec.get("name", ""), avg_h, sr_h)
            sr_mults[idx_b] = s_m
            wkt_mults[idx_b] = w_m

        runs_map = np.array([0, 1, 2, 3, 4, 0, 6, 0, 1], dtype=np.int32)
        bat_runs_map = np.array([0, 1, 2, 3, 4, 0, 6, 0, 0], dtype=np.int32)

        sim_scores = np.full(n_sims, current_score, dtype=np.int32)
        sim_wkts = np.full(n_sims, wickets, dtype=np.int32)
        striker_idx = np.zeros(n_sims, dtype=np.int32)
        non_striker_idx = np.ones(n_sims, dtype=np.int32)
        next_batter_idx = np.full(n_sims, min(2, n_batters - 1), dtype=np.int32)
        batter_runs = np.zeros((n_sims, n_batters), dtype=np.int32)
        row_idx = np.arange(n_sims)

        for step in range(balls_remaining):
            active = sim_wkts < 10
            if innings == 2 and target > 0:
                active = active & (sim_scores < target)
            if not np.any(active):
                break

            balls_left_now = balls_remaining - step
            ball_abs = start_legal_ball + step
            over_now = ball_abs // 6

            # Dynamic phase adjustment across remaining overs
            step_probs = base_probs.copy()
            if fmt == "T20":
                if over_now < 6:
                    step_probs[4] *= 1.10
                elif balls_left_now <= 30:
                    step_probs[4] *= 1.30
                    step_probs[6] *= 1.40
                    step_probs[7] *= 1.25
                    step_probs[0] *= 0.82
            elif fmt == "ODI":
                if over_now < 10:
                    step_probs[6] *= 0.70
                    step_probs[0] *= 1.15
                elif balls_left_now <= 60:
                    step_probs[4] *= 1.25
                    step_probs[6] *= 1.35
                    step_probs[7] *= 1.20

            step_probs = step_probs / step_probs.sum()

            # Vectorized inverse-CDF draw modulated by active striker's skill
            s_mult = sr_mults[striker_idx]
            w_mult = wkt_mults[striker_idx]

            p_mat = np.broadcast_to(step_probs, (n_sims, 9)).copy()
            p_mat[:, 4] *= s_mult
            p_mat[:, 6] *= s_mult
            p_mat[:, 7] *= w_mult
            p_mat /= p_mat.sum(axis=1, keepdims=True)

            cdf = np.cumsum(p_mat, axis=1)
            cdf[:, -1] = 1.0
            u = rng.random(n_sims)[:, None]
            outcomes = np.argmax(cdf >= u, axis=1)

            r_gain = np.where(active, runs_map[outcomes], 0)
            b_gain = np.where(active, bat_runs_map[outcomes], 0)
            is_w = active & (outcomes == 7)

            sim_scores += r_gain
            batter_runs[row_idx, striker_idx] += b_gain

            # Wicket brings in next batter
            if np.any(is_w):
                sim_wkts = np.where(is_w, sim_wkts + 1, sim_wkts)
                new_s = np.minimum(next_batter_idx, n_batters - 1)
                striker_idx = np.where(is_w, new_s, striker_idx)
                next_batter_idx = np.where(is_w, np.minimum(next_batter_idx + 1, n_batters - 1), next_batter_idx)

            # Strike rotation on odd runs (1, 3) and end of over
            odd_rot = active & (~is_w) & ((b_gain == 1) | (b_gain == 3))
            if np.any(odd_rot):
                tmp = striker_idx.copy()
                striker_idx = np.where(odd_rot, non_striker_idx, striker_idx)
                non_striker_idx = np.where(odd_rot, tmp, non_striker_idx)

            if (ball_abs + 1) % 6 == 0:
                tmp = striker_idx.copy()
                striker_idx = np.where(active, non_striker_idx, striker_idx)
                non_striker_idx = np.where(active, tmp, non_striker_idx)

        p10 = int(np.percentile(sim_scores, 10))
        p50 = int(np.percentile(sim_scores, 50))
        p90 = int(np.percentile(sim_scores, 90))
        mean_score = round(float(np.mean(sim_scores)), 1)

        if innings == 2 and target > 0:
            win_flags = (sim_scores >= target).astype(np.float64)
            win_p = round(float(np.mean(win_flags)), 3)
            # 80% normal-approx confidence interval on Monte Carlo probability + sample spread
            se = float(np.sqrt(max(1e-6, win_p * (1.0 - win_p)) / max(1, n_sims)))
            margin = max(0.02, 1.2816 * se)
            iv_low = round(max(0.0, win_p - margin), 3)
            iv_high = round(min(1.0, win_p + margin), 3)
        else:
            z_scores = (sim_scores - par) / 18.0
            win_probs_per_sim = 1.0 / (1.0 + np.exp(-1.4 * z_scores))
            win_p = round(float(np.mean(win_probs_per_sim)), 3)
            iv_low = round(float(np.percentile(win_probs_per_sim, 10)), 3)
            iv_high = round(float(np.percentile(win_probs_per_sim, 90)), 3)

        # Pressure index
        if innings == 2 and balls_remaining > 0 and target > 0:
            rrr = max(0, target - current_score) / (balls_remaining / 6.0)
            pressure = min(100.0, max(0.0, (rrr - 6.0) * 8.0 + wickets * 3.5))
        else:
            crr = current_score / max(1.0, (max_balls - balls_remaining) / 6.0)
            pressure = min(100.0, max(0.0, (8.5 - crr) * 6.0 + wickets * 4.0))

        # Top-scorer probabilities from exact same simulated batter trajectories
        top_idx = np.argmax(batter_runs[:, :len(lineup_specs)], axis=1)
        top_counts = np.bincount(top_idx, minlength=len(lineup_specs))
        lineup_top = []
        for idx_b, b_spec in enumerate(lineup_specs[:5]):
            b_arr = batter_runs[:, idx_b]
            lineup_top.append({
                "batter": b_spec.get("name", f"Batter {idx_b + 1}"),
                "p_top_scorer_pct": round(float(top_counts[idx_b] / n_sims) * 100.0, 1),
                "p_30_plus_pct": round(float(np.mean(b_arr >= 30)) * 100.0, 1),
                "p_50_plus_pct": round(float(np.mean(b_arr >= 50)) * 100.0, 1),
                "expected_added_runs": round(float(np.mean(b_arr)), 1),
            })

        drivers = self.explain_prediction_drivers(state, base_probs, win_p, par)

        return {
            "projected_score": int(p50),
            "mean_score": mean_score,
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "win_probability": win_p,
            "win_prob_interval_80": [iv_low, iv_high],
            "pressure_index": round(pressure, 1),
            "simulations": n_sims,
            "drivers": drivers,
            "coupled_top_scorers": lineup_top,
        }

    def explain_prediction_drivers(
        self,
        state: dict,
        probs: Optional[np.ndarray] = None,
        win_prob: float = 0.5,
        par_score: float = 165.0,
        prev_win_prob: Optional[float] = None,
    ) -> List[str]:
        """Generates top plain-language drivers explaining the prediction and any WPA swing."""
        drivers: List[str] = []
        innings = int(state.get("innings", 1))
        wkts = int(state.get("wickets", 0))
        score = int(state.get("current_score", 0))
        target = int(state.get("target", 0))
        balls_rem = int(state.get("balls_remaining", 120))
        rrr = float(state.get("rrr", 0.0) or 0.0)
        batter = state.get("batter", "")

        if prev_win_prob is not None:
            wpa_pts = round((win_prob - prev_win_prob) * 100.0, 1)
            if abs(wpa_pts) >= 1.5:
                direction = "rose" if wpa_pts > 0 else "dropped"
                drivers.append(f"Win probability {direction} {abs(wpa_pts):.1f} pts on last delivery")

        if innings == 2 and target > 0 and balls_rem > 0:
            need = max(0, target - score)
            calc_rrr = need / (balls_rem / 6.0)
            eff_rrr = rrr if rrr > 0 else calc_rrr
            drivers.append(f"Required rate {eff_rrr:.1f} ({need} off {balls_rem} balls)")
        else:
            drivers.append(f"Projected vs venue par {par_score:.0f}")

        if wkts >= 5:
            drivers.append(f"Lower-order exposure ({wkts} wickets down)")
        elif wkts <= 2 and balls_rem <= 36:
            drivers.append(f"Wickets in hand ({10 - wkts} left) for death surge")

        if batter and batter in self.batter_priors:
            b_sr = self.batter_priors[batter]["sr"]
            drivers.append(f"Striker prior SR {b_sr:.1f} ({batter})")

        return drivers[:3]

    @staticmethod
    def compute_dls_target(
        team1_score: int,
        overs_team1_max: float = 20.0,
        overs_team2_max: float = 20.0,
        wickets_lost: int = 0,
        overs_left_after_stop: Optional[float] = None,
        format_name: str = "T20",
    ) -> Dict[str, Any]:
        """
        DLS-style exponential resource target adjustment for rain/reduced-overs games (Feature A9).
        Uses calibrated standard exponential resource decay R(u, w) = Z(w) * (1 - exp(-b(w) * u)).
        """
        fmt = format_name.upper()
        base_overs = 50.0 if fmt == "ODI" else 20.0

        def _resource_pct(overs_rem: float, wkts: int) -> float:
            if overs_rem <= 0 or wkts >= 10:
                return 0.0
            frac_w = min(9, max(0, wkts)) / 10.0
            # At 0 wickets, asymptotic Z(0)=100%, b scaled to match 100% at base_overs
            z_w = 100.0 * (1.0 - 0.72 * (frac_w ** 1.35))
            b_w = (2.2 / base_overs) * (1.0 + 1.4 * frac_w)
            raw = z_w * (1.0 - np.exp(-b_w * overs_rem))
            full_raw = 100.0 * (1.0 - np.exp(-(2.2 / base_overs) * base_overs))
            return float(np.clip((raw / full_raw) * 100.0, 0.0, 100.0))

        r1 = _resource_pct(overs_team1_max, 0)
        eff_t2_overs = overs_left_after_stop if overs_left_after_stop is not None else overs_team2_max
        r2 = _resource_pct(eff_t2_overs, wickets_lost) if overs_left_after_stop is not None else _resource_pct(overs_team2_max, 0)

        par_score = int(np.floor(team1_score * (r2 / max(1e-6, r1))))
        revised_target = par_score + 1
        return {
            "format": fmt,
            "team1_score": team1_score,
            "team1_resource_pct": round(r1, 2),
            "team2_resource_pct": round(r2, 2),
            "par_score": par_score,
            "revised_target": revised_target,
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
        n_sims: int = 5000,
        seed: Optional[int] = None,
    ) -> list:
        """
        Coupled simulation-derived top-scorer and milestone odds.
        For T20/ODI, runs the coupled ball-by-ball innings simulator with the ordered batting lineup;
        for Test format, runs parametric session-length run distributions.
        """
        if not batters:
            return []

        fmt = format.upper()
        if fmt in ("T20", "ODI"):
            ordered = sorted(batters, key=lambda b: int(b.get("position", 1)))
            full_lineup = list(ordered)
            while len(full_lineup) < 11:
                pos_fill = len(full_lineup) + 1
                full_lineup.append({"name": f"Lineup Slot {pos_fill}", "position": pos_fill, "average": 14.0, "strike_rate": 105.0})

            max_balls = 300 if fmt == "ODI" else 120
            rng = np.random.default_rng(seed)
            base_state = {
                "format": fmt, "innings": 1, "over": 0, "ball": 1,
                "current_score": 0, "wickets": 0, "balls_remaining": max_balls,
                "venue": venue, "batter": ordered[0].get("name", "Opener"),
            }
            base_probs = self.get_ball_outcome_probs(base_state).astype(np.float64)
            base_probs = np.maximum(base_probs, 1e-9)
            base_probs /= base_probs.sum()

            n_bat = len(full_lineup)
            sr_mults = np.ones(n_bat, dtype=np.float64)
            wkt_mults = np.ones(n_bat, dtype=np.float64)
            for idx_b, b_spec in enumerate(full_lineup):
                avg_h = float(b_spec["average"]) if b_spec.get("average") is not None else None
                sr_h = float(b_spec["strike_rate"]) if b_spec.get("strike_rate") is not None else None
                s_m, w_m = self._batter_skill_multipliers(b_spec.get("name", ""), avg_h, sr_h)
                sr_mults[idx_b] = s_m
                wkt_mults[idx_b] = w_m

            bat_runs_map = np.array([0, 1, 2, 3, 4, 0, 6, 0, 0], dtype=np.int32)
            sim_wkts = np.zeros(n_sims, dtype=np.int32)
            striker_idx = np.zeros(n_sims, dtype=np.int32)
            non_striker_idx = np.ones(n_sims, dtype=np.int32)
            next_batter_idx = np.full(n_sims, min(2, n_bat - 1), dtype=np.int32)
            batter_runs = np.zeros((n_sims, n_bat), dtype=np.int32)
            row_idx = np.arange(n_sims)

            for step in range(max_balls):
                active = sim_wkts < 10
                if not np.any(active):
                    break
                balls_left_now = max_balls - step
                over_now = step // 6
                step_probs = base_probs.copy()
                if fmt == "T20" and balls_left_now <= 30:
                    step_probs[4] *= 1.30
                    step_probs[6] *= 1.40
                    step_probs[7] *= 1.25
                    step_probs[0] *= 0.82
                elif fmt == "ODI" and balls_left_now <= 60:
                    step_probs[4] *= 1.25
                    step_probs[6] *= 1.35
                step_probs /= step_probs.sum()

                p_mat = np.broadcast_to(step_probs, (n_sims, 9)).copy()
                p_mat[:, 4] *= sr_mults[striker_idx]
                p_mat[:, 6] *= sr_mults[striker_idx]
                p_mat[:, 7] *= wkt_mults[striker_idx]
                p_mat /= p_mat.sum(axis=1, keepdims=True)

                cdf = np.cumsum(p_mat, axis=1)
                cdf[:, -1] = 1.0
                outcomes = np.argmax(cdf >= rng.random(n_sims)[:, None], axis=1)

                b_gain = np.where(active, bat_runs_map[outcomes], 0)
                is_w = active & (outcomes == 7)
                batter_runs[row_idx, striker_idx] += b_gain

                if np.any(is_w):
                    sim_wkts = np.where(is_w, sim_wkts + 1, sim_wkts)
                    striker_idx = np.where(is_w, np.minimum(next_batter_idx, n_bat - 1), striker_idx)
                    next_batter_idx = np.where(is_w, np.minimum(next_batter_idx + 1, n_bat - 1), next_batter_idx)

                odd_rot = active & (~is_w) & ((b_gain == 1) | (b_gain == 3))
                if np.any(odd_rot):
                    tmp = striker_idx.copy()
                    striker_idx = np.where(odd_rot, non_striker_idx, striker_idx)
                    non_striker_idx = np.where(odd_rot, tmp, non_striker_idx)
                if (step + 1) % 6 == 0:
                    tmp = striker_idx.copy()
                    striker_idx = np.where(active, non_striker_idx, striker_idx)
                    non_striker_idx = np.where(active, tmp, non_striker_idx)

            queried_runs = batter_runs[:, :len(ordered)]
            top_indices = np.argmax(queried_runs, axis=1)
            top_counts = np.bincount(top_indices, minlength=len(ordered))
            results = []
            for i, b in enumerate(ordered):
                runs = queried_runs[:, i]
                results.append({
                    "batter": b.get("name", f"Batter {i+1}"),
                    "batting_position": b.get("position", i + 1),
                    "p_top_scorer_pct": round(float(top_counts[i] / n_sims) * 100.0, 1),
                    "p_50_plus_pct": round(float(np.mean(runs >= 50)) * 100.0, 1),
                    "p_100_plus_pct": round(float(np.mean(runs >= 100)) * 100.0, 1),
                    "p_duck_pct": round(float(np.mean(runs == 0)) * 100.0, 1),
                    "projected_runs_p10": int(np.percentile(runs, 10)),
                    "projected_runs_p50": int(np.percentile(runs, 50)),
                    "projected_runs_p90": int(np.percentile(runs, 90)),
                    "expected_mean_runs": round(float(np.mean(runs)), 1),
                    "simulation_method": "COUPLED_INNINGS_MONTE_CARLO",
                })
            results.sort(key=lambda x: x["p_top_scorer_pct"], reverse=True)
            return results

        # TEST fallback: parametric batting distribution
        rng = np.random.default_rng(seed)
        sim_scores_matrix = []
        batter_names = []
        for idx, b in enumerate(batters):
            batter_names.append(b.get("name", f"Batter {idx+1}"))
            pos = b.get("position", idx + 1)
            recent_avg = float(b.get("average", 35.0) or 35.0)
            recent_sr = float(b.get("strike_rate", 55.0) or 55.0)
            exp_balls = max(15, int(90 * np.exp(-0.15 * (pos - 1))))
            alpha = max(1.2, recent_avg / 14.0)
            beta = recent_avg / alpha
            sim_runs = np.clip(np.round(rng.gamma(shape=alpha, scale=beta, size=n_sims)), 0, max(40, int(exp_balls * (recent_sr / 100.0) * 2.2))).astype(int)
            sim_scores_matrix.append(sim_runs)

        sim_scores_arr = np.array(sim_scores_matrix)
        top_counts = np.bincount(np.argmax(sim_scores_arr, axis=0), minlength=len(batters))
        results = []
        for i, b in enumerate(batters):
            runs = sim_scores_arr[i]
            results.append({
                "batter": batter_names[i],
                "batting_position": b.get("position", i + 1),
                "p_top_scorer_pct": round(float(top_counts[i] / n_sims) * 100, 1),
                "p_50_plus_pct": round(float(np.mean(runs >= 50)) * 100, 1),
                "p_100_plus_pct": round(float(np.mean(runs >= 100)) * 100, 1),
                "p_duck_pct": round(float(np.mean(runs == 0)) * 100, 1),
                "projected_runs_p10": int(np.percentile(runs, 10)),
                "projected_runs_p50": int(np.percentile(runs, 50)),
                "projected_runs_p90": int(np.percentile(runs, 90)),
                "expected_mean_runs": round(float(np.mean(runs)), 1),
                "simulation_method": "PARAMETRIC_TEST_DISTRIBUTION",
            })
        results.sort(key=lambda x: x["p_top_scorer_pct"], reverse=True)
        return results

# Global simulator instance
simulator = PitchIQSimulator()
