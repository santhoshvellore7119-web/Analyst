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
MULTIFORMAT_PRIORS_JSON = os.path.join(SAVED_DIR, "player_priors_multiformat.json")
FORMAT_REGISTRY_JSON = os.path.join(SAVED_DIR, "format_registry.json")
TEST_WDL_TXT = os.path.join(SAVED_DIR, "test_wdl_model.txt")
TEST_WDL_META = os.path.join(SAVED_DIR, "test_wdl_meta.json")
WINPROB_CALIBRATOR_JSON = os.path.join(SAVED_DIR, "winprob_calibrator.json")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
RUNTIME_PRIORS_JSON = os.path.join(DATA_DIR, "runtime_priors.json")
ADAPTED_MODEL_TXT = os.path.join(DATA_DIR, "adapted_ball_outcome_model.txt")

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
        self.multiformat_priors: Dict[str, Dict[str, Any]] = {}
        self.test_wdl_model = None
        self.test_wdl_meta: Dict[str, Any] = {}
        self.winprob_calibrator: Dict[str, Dict[str, float]] = {}
        self.format_bundles: Dict[str, Dict[str, Any]] = {}
        self.format_registry = {
            "IPL": {"ui_enabled": False, "status": "UNLOADED"},
            "T20": {"ui_enabled": False, "status": "UNLOADED"},
            "ODI": {"ui_enabled": False, "status": "UNLOADED"},
            "TEST": {"ui_enabled": False, "status": "UNLOADED"},
        }
        self.baseline_probs = np.array([0.30, 0.37, 0.06, 0.005, 0.11, 1e-6, 0.05, 0.05, 0.054])
        self.load_model()

    def apply_online_priors(
        self,
        batter_priors: Optional[Dict[str, Dict[str, float]]] = None,
        bowler_priors: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        """Hot-updates in-memory player priors after fast online Bayesian learning."""
        if isinstance(batter_priors, dict):
            self.batter_priors.update(batter_priors)
        if isinstance(bowler_priors, dict):
            self.bowler_priors.update(bowler_priors)

    def _load_bundle(self, model_path: str, meta_path: Optional[str]) -> Optional[Dict[str, Any]]:
        """Loads a single format LightGBM booster and its paired metadata dict."""
        if not model_path or not os.path.exists(model_path):
            return None
        booster = lgb.Booster(model_file=model_path)
        meta: Dict[str, Any] = {}
        if meta_path and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        return {
            "artifact": os.path.basename(model_path),
            "booster": booster,
            "feature_cols": meta.get("feature_cols", self.feature_cols),
            "encoders": meta.get("encoders", self.encoders),
            "venue_par": meta.get("venue_par", {}),
            "global_par": meta.get("global_par", 165.0),
            "batter_defaults": meta.get("batter_defaults", self.batter_defaults),
            "bowler_defaults": meta.get("bowler_defaults", self.bowler_defaults),
            "baseline_probs": np.array(meta["baseline_probs"]) if meta.get("baseline_probs") else self.baseline_probs,
        }

    def load_model(self):
        self.format_bundles = {}
        try:
            default_bundle = self._load_bundle(MODEL_TXT, META_JSON)
            if default_bundle is not None:
                self.model = default_bundle["booster"]
                self.feature_cols = default_bundle["feature_cols"]
                self.venue_par = default_bundle["venue_par"]
                self.global_par = default_bundle["global_par"]
                self.encoders = default_bundle["encoders"]
                self.batter_defaults = default_bundle["batter_defaults"]
                self.bowler_defaults = default_bundle["bowler_defaults"]
                self.baseline_probs = default_bundle["baseline_probs"]
                self.format_bundles["T20"] = default_bundle
                self.format_bundles["IPL"] = default_bundle

            if os.path.exists(PRIORS_JSON):
                with open(PRIORS_JSON, "r", encoding="utf-8") as f:
                    priors = json.load(f)
                    self.batter_priors = priors.get("batters", {})
                    self.bowler_priors = priors.get("bowlers", {})

            if os.path.exists(RUNTIME_PRIORS_JSON):
                try:
                    with open(RUNTIME_PRIORS_JSON, "r", encoding="utf-8") as f:
                        rt_priors = json.load(f)
                    self.apply_online_priors(rt_priors.get("batters"), rt_priors.get("bowlers"))
                except Exception:
                    pass

            if os.path.exists(ADAPTED_MODEL_TXT):
                try:
                    adapted_b = lgb.Booster(model_file=ADAPTED_MODEL_TXT)
                    self.model = adapted_b
                    for k in ("IPL", "T20"):
                        if k in self.format_bundles:
                            self.format_bundles[k]["booster"] = adapted_b
                except Exception:
                    pass

            if os.path.exists(MULTIFORMAT_PRIORS_JSON):
                with open(MULTIFORMAT_PRIORS_JSON, "r", encoding="utf-8") as f:
                    mf_p = json.load(f)
                    if isinstance(mf_p.get("formats"), dict):
                        self.multiformat_priors = mf_p["formats"]

            if os.path.exists(TEST_WDL_TXT) and os.path.exists(TEST_WDL_META):
                self.test_wdl_model = lgb.Booster(model_file=TEST_WDL_TXT)
                with open(TEST_WDL_META, "r", encoding="utf-8") as f:
                    self.test_wdl_meta = json.load(f)
            else:
                self.test_wdl_model = None
                self.test_wdl_meta = {}

            if os.path.exists(WINPROB_CALIBRATOR_JSON):
                with open(WINPROB_CALIBRATOR_JSON, "r", encoding="utf-8") as f:
                    cal_doc = json.load(f)
                    self.winprob_calibrator = cal_doc.get("calibrators", {}) if isinstance(cal_doc, dict) else {}
            else:
                self.winprob_calibrator = {}

            if os.path.exists(FORMAT_REGISTRY_JSON):
                with open(FORMAT_REGISTRY_JSON, "r", encoding="utf-8") as f:
                    reg = json.load(f)
                    formats = reg.get("formats") if isinstance(reg.get("formats"), dict) else {}
                    updated_registry: Dict[str, Any] = {}
                    for fmt_key, entry in formats.items():
                        fmt = str(fmt_key).upper()
                        rec = dict(entry) if isinstance(entry, dict) else {}
                        artifact = rec.get("artifact")
                        requested_enabled = bool(rec.get("ui_enabled", False))
                        loaded_ok = False
                        if requested_enabled and artifact:
                            m_path = os.path.join(SAVED_DIR, artifact)
                            meta_name = "model_meta.json" if fmt in ("IPL", "T20") else f"model_meta_{fmt.lower()}.json"
                            meta_path = os.path.join(SAVED_DIR, meta_name)
                            if fmt in self.format_bundles and artifact == "ball_outcome_model.txt":
                                loaded_ok = True
                            else:
                                try:
                                    b = self._load_bundle(m_path, meta_path)
                                    if b is not None:
                                        self.format_bundles[fmt] = b
                                        loaded_ok = True
                                except Exception as ex:
                                    print(f"Warning loading {fmt} model ({artifact}): {ex}")
                        # Only mark ui_enabled=True when the format's model is genuinely loaded & used
                        rec["model_loaded"] = loaded_ok
                        rec["ui_enabled"] = bool(requested_enabled and loaded_ok)
                        if requested_enabled and not loaded_ok:
                            rec["status"] = "ARTIFACT_MISSING"
                        updated_registry[fmt] = rec
                    if updated_registry:
                        self.format_registry = updated_registry
            else:
                for k in ("IPL", "T20"):
                    if k in self.format_bundles:
                        self.format_registry[k] = {"ui_enabled": True, "artifact": "ball_outcome_model.txt", "status": "GATES_PASSED", "model_loaded": True}
        except Exception as e:
            print(f"Warning loading LightGBM native model: {e}")

    def is_format_enabled(self, fmt: str) -> bool:
        norm = self._normalize_format(fmt)
        entry = self.format_registry.get(norm, {})
        return bool(entry.get("ui_enabled", False) and norm in self.format_bundles)

    @staticmethod
    def _normalize_format(fmt: Optional[str]) -> str:
        f = str(fmt or "T20").upper().strip()
        if f in ("T20I", "IT20"):
            return "T20"
        return f

    def _apply_winprob_calibration(self, fmt: str, innings: int, raw_prob: float) -> float:
        cal = self.winprob_calibrator.get(f"{fmt}_{innings}") or self.winprob_calibrator.get(f"T20_{innings}")
        if not cal:
            return round(float(raw_prob), 3)
        p_c = float(np.clip(raw_prob, 1e-3, 1.0 - 1e-3))
        if "w_pos" in cal and "w_neg" in cal:
            w_pos = float(cal["w_pos"])
            w_neg = float(cal["w_neg"])
            b = float(cal.get("b", 0.0))
            logit_cal = w_pos * float(np.log(p_c)) + w_neg * float(np.log(1.0 - p_c)) + b
            return round(float(1.0 / (1.0 + np.exp(-float(np.clip(logit_cal, -15.0, 15.0))))), 3)
        z = float(np.log(p_c / (1.0 - p_c)))
        a = float(cal.get("a", 1.0))
        b = float(cal.get("b", 0.0))
        cal_z = float(np.clip(a * z + b, -15.0, 15.0))
        return round(float(1.0 / (1.0 + np.exp(-cal_z))), 3)

    def _resolve_bundle(self, state: Optional[dict] = None) -> Optional[Dict[str, Any]]:
        fmt = self._normalize_format((state or {}).get("format"))
        if fmt in self.format_bundles:
            return self.format_bundles[fmt]
        if "T20" in self.format_bundles:
            return self.format_bundles["T20"]
        if self.model is not None:
            return {
                "artifact": "ball_outcome_model.txt",
                "booster": self.model,
                "encoders": self.encoders,
                "venue_par": self.venue_par,
                "global_par": self.global_par,
                "batter_defaults": self.batter_defaults,
                "bowler_defaults": self.bowler_defaults,
                "baseline_probs": self.baseline_probs,
            }
        return None

    @staticmethod
    def _phase_for_over(fmt: str, over: int) -> str:
        if fmt == "ODI":
            return "powerplay_1" if over < 10 else ("powerplay_2" if over < 40 else "powerplay_3")
        if fmt == "TEST":
            return f"session_{(over // 30) % 3 + 1}"
        return "powerplay" if over < 6 else ("middle" if over < 15 else "death")

    def _predict_batch_probs(self, states_mat: np.ndarray, fmt: str = "T20") -> np.ndarray:
        """Predicts 9-class ball outcome probabilities for a batch of state feature rows."""
        bundle = self._resolve_bundle({"format": fmt})
        booster = bundle["booster"] if bundle else self.model
        if booster is None:
            base = bundle["baseline_probs"] if bundle else self.baseline_probs
            return np.tile(base, (len(states_mat), 1))
        n_expected = booster.num_feature()
        if n_expected > states_mat.shape[1]:
            raise ValueError(f"Feature schema mismatch: booster expects {n_expected} features, got {states_mat.shape[1]}")
        probs = booster.predict(states_mat[:, :n_expected])
        probs = np.maximum(probs, 1e-9)
        return probs / probs.sum(axis=1, keepdims=True)

    def _build_feature_row(self, state: dict, bundle: Optional[Dict[str, Any]] = None) -> np.ndarray:
        bundle = bundle or self._resolve_bundle(state)
        fmt = self._normalize_format(state.get("format"))
        encs = bundle["encoders"] if bundle else self.encoders
        bat_defs = bundle["batter_defaults"] if bundle else self.batter_defaults
        bowl_defs = bundle["bowler_defaults"] if bundle else self.bowler_defaults
        v_par_map = bundle["venue_par"] if bundle else self.venue_par
        g_par = bundle["global_par"] if bundle else self.global_par

        over = int(state.get("over", 0))
        phase_str = state.get("phase") or self._phase_for_over(fmt, over)
        phase_enc = encs.get("phase", {}).get(str(phase_str).lower(), -1)
        hand_enc = encs.get("batter_hand", {}).get(str(state.get("batter_hand", "RHB")), -1)
        bowler_type_raw = str(state.get("bowler_type", "Right-arm Pace"))
        btype_map = encs.get("bowler_type", {})
        bowler_type_enc = btype_map.get(bowler_type_raw, btype_map.get("Pace" if "Pace" in bowler_type_raw else "", -1))

        bat_map = self.multiformat_priors.get(fmt, {}).get("batters") or self.batter_priors
        bowl_map = self.multiformat_priors.get(fmt, {}).get("bowlers") or self.bowler_priors
        bat_p = bat_map.get(state.get("batter", ""), bat_defs)
        bowl_p = bowl_map.get(state.get("bowler", ""), bowl_defs)

        return np.array([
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
            v_par_map.get(state.get("venue"), g_par),
            bat_p.get("sr", bat_defs["sr"]),
            bat_p.get("dot_pct", bat_defs["dot_pct"]),
            bat_p.get("boundary_pct", bat_defs["boundary_pct"]),
            bat_p.get("out_pct", bat_defs["out_pct"]),
            bowl_p.get("econ", bowl_defs["econ"]),
            bowl_p.get("dot_pct", bowl_defs["dot_pct"]),
            bowl_p.get("boundary_pct", bowl_defs["boundary_pct"]),
            bowl_p.get("wkt_pct", bowl_defs["wkt_pct"]),
        ], dtype=float)

    def get_ball_outcome_probs(self, state: dict) -> np.ndarray:
        """
        Predict outcome probabilities for the current ball using the format-specific LightGBM model.
        Returns array of length 9: [dot, 1, 2, 3, 4, 5, 6, wicket, extra].
        """
        bundle = self._resolve_bundle(state)
        booster = bundle["booster"] if bundle else self.model
        if booster is None:
            return bundle["baseline_probs"] if bundle else self.baseline_probs

        features = self._build_feature_row(state, bundle=bundle)
        n_expected = booster.num_feature()
        if n_expected > len(features):
            raise ValueError(f"Feature schema mismatch: booster expects {n_expected} features, got {len(features)}")
        X = np.array([features[:n_expected]], dtype=float)
        probs = np.asarray(booster.predict(X)[0], dtype=float)
        probs = np.maximum(probs, 1e-9)
        return probs / probs.sum()

    def _batter_skill_multipliers(self, batter_name: str, avg_hint: Optional[float] = None, sr_hint: Optional[float] = None, fmt: str = "T20") -> tuple:
        """Returns (scoring_mult, wicket_mult) relative to league prior for coupled simulations."""
        fmt_u = self._normalize_format(fmt)
        bat_map = self.multiformat_priors.get(fmt_u, {}).get("batters") or self.batter_priors
        bat_defs = self.multiformat_priors.get(fmt_u, {}).get("batter_defaults") or self.batter_defaults
        p = bat_map.get(batter_name, {})
        sr = sr_hint if sr_hint is not None else p.get("sr", bat_defs["sr"])
        out_pct = p.get("out_pct", bat_defs["out_pct"])
        if avg_hint is not None and avg_hint > 0 and sr > 0:
            # Expected dismissal rate per ball ~= sr / (avg * 100)
            out_pct = min(0.18, max(0.015, (sr / 100.0) / avg_hint))
        sr_mult = float(np.clip(sr / max(60.0, bat_defs["sr"]), 0.65, 1.45))
        wkt_mult = float(np.clip(out_pct / max(0.015, bat_defs["out_pct"]), 0.60, 1.80))
        return sr_mult, wkt_mult

    def _run_coupled_paths(
        self,
        state: dict,
        n_sims: int,
        rng: np.random.Generator,
        lineup_specs: List[Dict[str, Any]],
    ) -> tuple:
        """
        Core vectorized ball-by-ball simulator updating LightGBM probabilities once per over
        and re-drawing legal balls after wides/no-balls.
        Returns (sim_scores, sim_wkts, batter_runs, base_probs).
        """
        innings = int(state.get("innings", 1))
        current_score = int(state.get("current_score", 0))
        wickets = int(state.get("wickets", 0))
        balls_remaining = max(0, int(state.get("balls_remaining", 120)))
        target = int(state.get("target", 0))
        venue = state.get("venue", "")
        fmt = self._normalize_format(state.get("format"))
        bundle = self._resolve_bundle(state)
        v_map = bundle["venue_par"] if bundle else self.venue_par
        g_par = bundle["global_par"] if bundle else self.global_par
        par = v_map.get(venue, g_par)
        max_balls = 300 if fmt == "ODI" else (600 if fmt == "TEST" else 120)
        start_legal_ball = max(0, max_balls - balls_remaining)

        n_batters = len(lineup_specs)
        sr_mults = np.ones(n_batters, dtype=np.float64)
        wkt_mults = np.ones(n_batters, dtype=np.float64)
        for idx_b, b_spec in enumerate(lineup_specs):
            b_name = b_spec.get("name", "__UNKNOWN_BATTER__")
            if b_name != "__UNKNOWN_BATTER__":
                avg_h = float(b_spec["average"]) if b_spec.get("average") is not None else None
                sr_h = float(b_spec["strike_rate"]) if b_spec.get("strike_rate") is not None else None
                sr_mults[idx_b], wkt_mults[idx_b] = self._batter_skill_multipliers(b_name, avg_h, sr_h, fmt=fmt)

        base_feature_row = self._build_feature_row(state, bundle=bundle)
        base_probs = self._predict_batch_probs(base_feature_row[None, :], fmt=fmt)[0]
        phase_map = (bundle["encoders"] if bundle else self.encoders).get("phase", {"death": 0, "middle": 1, "powerplay": 2})

        runs_map = np.array([0, 1, 2, 3, 4, 0, 6, 0, 1], dtype=np.int32)
        bat_runs_map = np.array([0, 1, 2, 3, 4, 0, 6, 0, 0], dtype=np.int32)

        sim_scores = np.full(n_sims, current_score, dtype=np.int32)
        sim_wkts = np.full(n_sims, wickets, dtype=np.int32)
        striker_idx = np.zeros(n_sims, dtype=np.int32)
        non_striker_idx = np.ones(n_sims, dtype=np.int32)
        next_batter_idx = np.full(n_sims, min(2, n_batters - 1), dtype=np.int32)
        batter_runs = np.zeros((n_sims, n_batters), dtype=np.int32)
        row_idx = np.arange(n_sims)

        over_probs_arr = None
        for step in range(balls_remaining):
            active = sim_wkts < 10
            if innings == 2 and target > 0:
                active = active & (sim_scores < target)
            if not np.any(active):
                break

            balls_left_now = balls_remaining - step
            ball_abs = start_legal_ball + step
            over_now = ball_abs // 6

            if step == 0 or (ball_abs % 6 == 0):
                X_batch = np.tile(base_feature_row, (10, 1))
                mean_sc = float(np.mean(sim_scores))
                crr_now = (mean_sc * 6.0 / max(1, ball_abs)) if ball_abs > 0 else (par / max(1.0, max_balls / 6.0))
                ph_str = self._phase_for_over(fmt, over_now)
                ph_id = phase_map.get(ph_str, 1)
                for w_v in range(10):
                    w_mask = (sim_wkts == w_v)
                    sc_w = float(np.mean(sim_scores[w_mask])) if np.any(w_mask) else mean_sc
                    crr_w = (sc_w * 6.0 / max(1, ball_abs)) if ball_abs > 0 else crr_now
                    X_batch[w_v, 1] = over_now
                    X_batch[w_v, 2] = 3
                    X_batch[w_v, 3] = ph_id
                    X_batch[w_v, 4] = sc_w
                    X_batch[w_v, 5] = w_v
                    X_batch[w_v, 6] = balls_left_now
                    X_batch[w_v, 7] = crr_w
                    if innings == 2 and target > 0:
                        rem_runs = max(0.0, target - sc_w)
                        X_batch[w_v, 9] = rem_runs
                        X_batch[w_v, 10] = rem_runs * 6.0 / max(1, balls_left_now)

                over_probs_arr = self._predict_batch_probs(X_batch, fmt=fmt)

            p_mat = over_probs_arr[np.clip(sim_wkts, 0, 9)].copy()
            p_mat[:, 4] *= sr_mults[striker_idx]
            p_mat[:, 6] *= sr_mults[striker_idx]
            p_mat[:, 7] *= wkt_mults[striker_idx]
            p_mat /= p_mat.sum(axis=1, keepdims=True)

            cdf = np.cumsum(p_mat, axis=1)
            cdf[:, -1] = 1.0
            outcomes = np.argmax(cdf >= rng.random(n_sims)[:, None], axis=1)

            r_gain = np.where(active, runs_map[outcomes], 0)
            b_gain = np.where(active, bat_runs_map[outcomes], 0)
            is_extra = active & (outcomes == 8)
            if np.any(is_extra):
                outcomes2 = np.argmax(cdf >= rng.random(n_sims)[:, None], axis=1)
                r_gain = r_gain + np.where(is_extra, runs_map[outcomes2], 0)
                b_gain = b_gain + np.where(is_extra, bat_runs_map[outcomes2], 0)
                is_w = active & ((outcomes == 7) | (is_extra & (outcomes2 == 7)))
            else:
                is_w = active & (outcomes == 7)

            sim_scores += r_gain
            batter_runs[row_idx, striker_idx] += b_gain

            if np.any(is_w):
                sim_wkts = np.where(is_w, sim_wkts + 1, sim_wkts)
                striker_idx = np.where(is_w, np.minimum(next_batter_idx, n_batters - 1), striker_idx)
                next_batter_idx = np.where(is_w, np.minimum(next_batter_idx + 1, n_batters - 1), next_batter_idx)

            odd_rot = active & (~is_w) & ((b_gain == 1) | (b_gain == 3))
            if np.any(odd_rot):
                tmp = striker_idx.copy()
                striker_idx = np.where(odd_rot, non_striker_idx, striker_idx)
                non_striker_idx = np.where(odd_rot, tmp, non_striker_idx)

            if (ball_abs + 1) % 6 == 0:
                tmp = striker_idx.copy()
                striker_idx = np.where(active, non_striker_idx, striker_idx)
                non_striker_idx = np.where(active, tmp, non_striker_idx)

        return sim_scores, sim_wkts, batter_runs, base_probs

    def simulate_innings(
        self,
        state: dict,
        n_sims: int = 5000,
        seed: Optional[int] = None,
        lineup: Optional[List[Dict[str, Any]]] = None,
    ) -> dict:
        """
        Coupled vectorized ball-by-ball Monte Carlo innings simulator.
        """
        rng = np.random.default_rng(seed)
        innings = int(state.get("innings", 1))
        current_score = int(state.get("current_score", 0))
        wickets = int(state.get("wickets", 0))
        balls_remaining = max(0, int(state.get("balls_remaining", 120)))
        target = int(state.get("target", 0))
        venue = state.get("venue", "")
        fmt = self._normalize_format(state.get("format"))
        bundle = self._resolve_bundle(state)
        v_map = bundle["venue_par"] if bundle else self.venue_par
        g_par = bundle["global_par"] if bundle else self.global_par
        par = v_map.get(venue, g_par)
        max_balls = 300 if fmt == "ODI" else (600 if fmt == "TEST" else 120)

        if innings == 2 and target > 0 and current_score >= target:
            return {
                "projected_score": current_score,
                "mean_score": float(current_score),
                "p10": current_score, "p50": current_score, "p90": current_score,
                "win_probability": 1.0, "win_prob_interval_80": [1.0, 1.0],
                "pressure_index": 0.0, "simulations": n_sims,
                "drivers": ["Target already achieved"],
            }

        if balls_remaining == 0 or wickets >= 10:
            win_p = 1.0 if (innings == 2 and target > 0 and current_score >= target) else (0.0 if innings == 2 else round(float(1.0 / (1.0 + np.exp(-1.15 * ((current_score - par) / 27.0)))), 3))
            return {
                "projected_score": current_score,
                "mean_score": float(current_score),
                "p10": current_score, "p50": current_score, "p90": current_score,
                "win_probability": win_p, "win_prob_interval_80": [win_p, win_p],
                "pressure_index": 100.0 if (innings == 2 and win_p == 0.0) else 50.0,
                "simulations": n_sims,
                "drivers": ["Innings complete" if balls_remaining == 0 else "All out"],
            }

        resolved_input = lineup or state.get("lineup")
        lineup_known = bool(resolved_input and len(resolved_input) >= max(2, 11 - wickets))

        if not resolved_input:
            striker_name = state.get("batter", "")
            non_striker_name = state.get("non_striker", "")
            lineup_specs = []
            if striker_name:
                lineup_specs.append({"name": striker_name})
            if non_striker_name and non_striker_name != striker_name:
                lineup_specs.append({"name": non_striker_name})
            while len(lineup_specs) < 11:
                lineup_specs.append({"name": "__UNKNOWN_BATTER__"})
        else:
            lineup_specs = [
                ({"name": item} if isinstance(item, str) else dict(item))
                for item in resolved_input
            ]
            while len(lineup_specs) < 11:
                lineup_specs.append({"name": "__UNKNOWN_BATTER__"})

        sim_scores, _, batter_runs, base_probs = self._run_coupled_paths(state, n_sims, rng, lineup_specs)

        p10 = int(np.percentile(sim_scores, 10))
        p50 = int(np.percentile(sim_scores, 50))
        p90 = int(np.percentile(sim_scores, 90))
        mean_score = round(float(np.mean(sim_scores)), 1)

        if not lineup_known:
            spread = max(8, int(round((p90 - p10) * 0.20)))
            p10 = max(current_score, p10 - spread // 2)
            p90 = p90 + spread // 2

        uncertainty_scale = 1.0 if lineup_known else 1.5
        if innings == 2 and target > 0:
            win_flags = (sim_scores >= target).astype(np.float64)
            raw_win_p = float(np.mean(win_flags))
            win_p = self._apply_winprob_calibration(fmt, innings, raw_win_p)
            se = float(np.sqrt(max(1e-6, win_p * (1.0 - win_p)) / max(1, n_sims)))
            margin = max(0.02, 1.2816 * se) * uncertainty_scale
            iv_low = round(max(0.0, win_p - margin), 3)
            iv_high = round(min(1.0, win_p + margin), 3)
        else:
            z_scores = (sim_scores - par) / (27.0 * uncertainty_scale)
            win_probs_per_sim = 1.0 / (1.0 + np.exp(-1.15 * z_scores))
            raw_win_p = float(np.mean(win_probs_per_sim))
            win_p = self._apply_winprob_calibration(fmt, innings, raw_win_p)
            iv_low = self._apply_winprob_calibration(fmt, innings, float(np.percentile(win_probs_per_sim, 10)))
            iv_high = self._apply_winprob_calibration(fmt, innings, float(np.percentile(win_probs_per_sim, 90)))

        # Pressure index
        if innings == 2 and balls_remaining > 0 and target > 0:
            rrr = max(0, target - current_score) / (balls_remaining / 6.0)
            pressure = min(100.0, max(0.0, (rrr - 6.0) * 8.0 + wickets * 3.5))
        else:
            crr = current_score / max(1.0, (max_balls - balls_remaining) / 6.0)
            pressure = min(100.0, max(0.0, (8.5 - crr) * 6.0 + wickets * 4.0))

        # Top-scorer probabilities from exact same simulated trajectories (real named batters only)
        named_indices = [idx_b for idx_b, b_spec in enumerate(lineup_specs) if b_spec.get("name") != "__UNKNOWN_BATTER__"]
        lineup_top = []
        if named_indices:
            sub_runs = batter_runs[:, named_indices]
            top_local = np.argmax(sub_runs, axis=1)
            top_counts = np.bincount(top_local, minlength=len(named_indices))
            for local_i, orig_i in enumerate(named_indices[:5]):
                b_spec = lineup_specs[orig_i]
                b_arr = batter_runs[:, orig_i]
                lineup_top.append({
                    "batter": b_spec.get("name"),
                    "p_top_scorer_pct": round(float(top_counts[local_i] / n_sims) * 100.0, 1),
                    "p_30_plus_pct": round(float(np.mean(b_arr >= 30)) * 100.0, 1),
                    "p_50_plus_pct": round(float(np.mean(b_arr >= 50)) * 100.0, 1),
                    "expected_added_runs": round(float(np.mean(b_arr)), 1),
                })

        drivers = self.explain_prediction_drivers(state, base_probs, win_p, par)
        if not lineup_known:
            drivers.append("Lineup incomplete: widened uncertainty using league priors")

        return {
            "projected_score": int(p50),
            "mean_score": mean_score,
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "win_probability": win_p,
            "win_prob_interval_80": [iv_low, iv_high],
            "lineup_known": lineup_known,
            "uncertainty_note": None if lineup_known else "Remaining batting lineup unavailable; widened confidence interval using causal league priors rather than inventing tailender ratings.",
            "pressure_index": round(pressure, 1),
            "simulations": n_sims,
            "drivers": drivers[:3],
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

        wdl_method = "PARAMETRIC_HEURISTIC"
        if self.test_wdl_model is not None and self.test_wdl_meta:
            over = int(state.get("over", 0) or 0)
            ball = int(state.get("ball", 1) or 1)
            innings_balls = max(1, int(state.get("balls_bowled") or (over * 6 + ball)))
            est_session_balls = ((max(1, day) - 1) * 3 + (max(1, session) - 1)) * 180
            cum_match_balls = int(state.get("cum_match_balls") or min(2700, max(innings_balls, est_session_balls + (innings_balls % 180))))
            balls_rem_match = max(0, 2700 - cum_match_balls)
            crr = float(state.get("crr") or (current_score * 6.0 / max(1, innings_balls)))
            if "batting_lead" in state and state["batting_lead"] is not None:
                batting_lead = float(state["batting_lead"])
            elif innings == 4 and target > 0:
                batting_lead = float(current_score - target + 1)
            elif innings == 1:
                batting_lead = float(current_score)
            else:
                batting_lead = float(current_score - int(state.get("trail_by", 0) or 0))
            is_chasing_4th = 1 if (innings == 4 and batting_lead < 1) else 0
            target_remaining = max(1.0, 1.0 - batting_lead) if is_chasing_4th else 0.0
            req_rpw = target_remaining / max(1.0, 10.0 - wickets) if is_chasing_4th else 0.0
            req_rr4 = target_remaining / max(1.0, balls_rem_match / 6.0) if is_chasing_4th else 0.0
            v_rates = self.test_wdl_meta.get("venue_draw_rates", {})
            v_draw = float(v_rates.get(state.get("venue", ""), self.test_wdl_meta.get("default_draw_rate", 0.20)))

            feat_row = np.array([[
                float(innings),
                float(cum_match_balls),
                float(min(5, max(1, day))),
                float(min(3, max(1, session))),
                float(balls_rem_match),
                float(current_score),
                float(wickets),
                float(innings_balls),
                float(crr),
                float(batting_lead),
                float(is_chasing_4th),
                float(target_remaining),
                float(req_rpw),
                float(req_rr4),
                float(v_draw),
            ]], dtype=np.float64)
            raw_scores = self.test_wdl_model.predict(feat_row, raw_score=True)[0]
            temp = max(0.05, float(self.test_wdl_meta.get("temperature", 1.0)))
            scaled = raw_scores / temp
            exps = np.exp(scaled - np.max(scaled))
            probs = exps / np.sum(exps)
            p_win, p_draw, p_loss = float(probs[0]), float(probs[1]), float(probs[2])
            wdl_method = "CALIBRATED_LGBM_TEST_WDL"
        elif innings == 4 and target > 0:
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
            "simulations": n_sims,
            "wdl_method": wdl_method,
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
        if fmt in ("IPL", "T20", "ODI"):
            ordered = sorted(batters, key=lambda b: int(b.get("position", 1)))
            full_lineup = list(ordered)
            while len(full_lineup) < 11:
                full_lineup.append({"name": "__UNKNOWN_BATTER__"})

            max_balls = 300 if fmt == "ODI" else 120
            rng = np.random.default_rng(seed)
            base_state = {
                "format": fmt, "innings": 1, "over": 0, "ball": 1,
                "current_score": 0, "wickets": 0, "balls_remaining": max_balls,
                "venue": venue, "batter": ordered[0].get("name", "Opener"),
            }
            _, _, batter_runs, _ = self._run_coupled_paths(base_state, n_sims, rng, full_lineup)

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
                    "p_30_plus_pct": round(float(np.mean(runs >= 30)) * 100.0, 1),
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
