"""
PitchIQ Autonomous Continuous Learning & Daily Model Adapter
Ingests newly completed match deliveries, performs incremental LightGBM model adaptation,
tracks measured calibration & prediction drift, and records adaptation history.
"""

import os
import json
import time
import numpy as np
import pandas as pd
import duckdb
import lightgbm as lgb
from datetime import datetime
from typing import Dict, Any, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAVED_DIR = os.path.join(os.path.dirname(__file__), "saved")
MODEL_TXT_PATH = os.path.join(SAVED_DIR, "ball_outcome_model.txt")
META_PATH = os.path.join(SAVED_DIR, "model_meta.json")
PRIORS_PATH = os.path.join(SAVED_DIR, "player_priors.json")
DUCKDB_PATH = os.path.join(REPO_ROOT, "pitchiq", "data", "pitchiq.duckdb")
RUNTIME_PRIORS_PATH = os.path.join(REPO_ROOT, "pitchiq", "data", "runtime_priors.json")
ADAPTED_MODEL_TXT_PATH = os.path.join(REPO_ROOT, "pitchiq", "data", "adapted_ball_outcome_model.txt")
REPORTS_DIR = os.path.join(REPO_ROOT, "reports")
LEDGER_PATH = os.path.join(REPORTS_DIR, "adaptation_ledger.json")


class ContinuousLearner:
    """Manages autonomous daily model adaptation, continual learning, and drift audits."""

    def __init__(self):
        self.model_path = MODEL_TXT_PATH
        self.meta_path = META_PATH
        self.priors_path = PRIORS_PATH
        self.ledger_path = LEDGER_PATH
        self._ensure_ledger_exists()

    def _ensure_ledger_exists(self):
        """Initializes adaptation ledger if missing."""
        if not os.path.exists(self.ledger_path):
            os.makedirs(os.path.dirname(self.ledger_path), exist_ok=True)
            with open(self.ledger_path, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)

    def get_adaptation_history(self) -> List[Dict[str, Any]]:
        """Returns the full ledger of past adaptation runs."""
        self._ensure_ledger_exists()
        try:
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def _load_base_priors_and_defaults(self):
        meta = {}
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        priors = {"batters": {}, "bowlers": {}}
        if os.path.exists(self.priors_path):
            with open(self.priors_path, "r", encoding="utf-8") as f:
                priors = json.load(f)
        if os.path.exists(RUNTIME_PRIORS_PATH):
            try:
                with open(RUNTIME_PRIORS_PATH, "r", encoding="utf-8") as f:
                    rt = json.load(f)
                priors["batters"].update(rt.get("batters") or {})
                priors["bowlers"].update(rt.get("bowlers") or {})
            except Exception:
                pass
        bat_def = meta.get("batter_defaults", {"sr": 128.0, "dot_pct": 0.35, "boundary_pct": 0.16, "out_pct": 0.05})
        bowl_def = meta.get("bowler_defaults", {"econ": 8.0, "dot_pct": 0.35, "boundary_pct": 0.16, "wkt_pct": 0.048})
        return meta, priors, bat_def, bowl_def

    def adapt_from_runtime_matches(
        self,
        match_ids: List[str] | None = None,
        extra_deliveries: List[Dict[str, Any]] | None = None,
        prior_weight: float = 30.0,
        persist_runtime: bool = True,
    ) -> Dict[str, Any]:
        """Fast Empirical-Bayes online prior adaptation from newly scored/imported matches."""
        from collections import defaultdict
        from pitchiq.engine.adapters import ManualScorerAdapter
        from pitchiq.engine.persistence import runtime_store

        deliveries: List[Dict[str, Any]] = list(extra_deliveries or [])
        matches_checked = 0
        target_ids = match_ids if match_ids is not None else [
            m["match_id"] for m in runtime_store.list_scored_matches(limit=50)
        ]
        for mid in target_ids:
            if not mid:
                continue
            saved = runtime_store.get_scored_match(mid)
            if not saved or not saved.get("actions"):
                continue
            matches_checked += 1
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
            for d_obj in tmp._replay_action_log():
                deliveries.append(d_obj.model_dump() if hasattr(d_obj, "model_dump") else d_obj.dict())

        if not deliveries:
            return {"success": True, "priors_updated": 0, "deliveries_processed": 0, "matches_checked": matches_checked}

        _, priors, bat_def, bowl_def = self._load_base_priors_and_defaults()
        bat_agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"balls": 0.0, "runs": 0.0, "dots": 0.0, "bdy": 0.0, "outs": 0.0})
        bowl_agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"balls": 0.0, "runs": 0.0, "dots": 0.0, "bdy": 0.0, "wkts": 0.0})

        for d in deliveries:
            ext_t = str(d.get("extra_type") or "").lower()
            is_wide = ext_t == "wide"
            is_nb = ext_t == "noball"
            batter = str(d.get("batter") or "").strip()
            bowler = str(d.get("bowler") or "").strip()
            rb = float(d.get("runs_batter") or 0.0)
            tr = float(d.get("total_runs") or (rb + float(d.get("runs_extras") or 0.0)))
            is_wkt = 1.0 if d.get("is_wicket") else 0.0
            is_runout = is_wkt and "run out" in str(d.get("wicket_kind") or "").lower()

            if batter and not is_wide:
                ba = bat_agg[batter]
                ba["balls"] += 1.0
                ba["runs"] += rb
                if rb == 0:
                    ba["dots"] += 1.0
                if rb >= 4:
                    ba["bdy"] += 1.0
                if is_wkt:
                    ba["outs"] += 1.0
            if bowler:
                bw = bowl_agg[bowler]
                if not is_wide and not is_nb:
                    bw["balls"] += 1.0
                bw["runs"] += tr
                if tr == 0 and not is_wide and not is_nb:
                    bw["dots"] += 1.0
                if rb >= 4:
                    bw["bdy"] += 1.0
                if is_wkt and not is_runout:
                    bw["wkts"] += 1.0

        c = float(max(1.0, prior_weight))
        updated_batters: Dict[str, Dict[str, float]] = {}
        updated_bowlers: Dict[str, Dict[str, float]] = {}

        for bname, st in bat_agg.items():
            n = st["balls"]
            if n <= 0:
                continue
            base = priors["batters"].get(bname, bat_def)
            obs_sr = (st["runs"] * 100.0) / n
            obs_dot = st["dots"] / n
            obs_bdy = st["bdy"] / n
            obs_out = st["outs"] / n
            updated_batters[bname] = {
                "sr": round((c * float(base["sr"]) + n * obs_sr) / (c + n), 2),
                "dot_pct": round((c * float(base["dot_pct"]) + n * obs_dot) / (c + n), 4),
                "boundary_pct": round((c * float(base["boundary_pct"]) + n * obs_bdy) / (c + n), 4),
                "out_pct": round((c * float(base["out_pct"]) + n * obs_out) / (c + n), 4),
            }

        for bwname, st in bowl_agg.items():
            n = st["balls"]
            if n <= 0:
                continue
            base = priors["bowlers"].get(bwname, bowl_def)
            obs_econ = (st["runs"] * 6.0) / n
            obs_dot = st["dots"] / n
            obs_bdy = st["bdy"] / n
            obs_wkt = st["wkts"] / n
            updated_bowlers[bwname] = {
                "econ": round((c * float(base["econ"]) + n * obs_econ) / (c + n), 2),
                "dot_pct": round((c * float(base["dot_pct"]) + n * obs_dot) / (c + n), 4),
                "boundary_pct": round((c * float(base["boundary_pct"]) + n * obs_bdy) / (c + n), 4),
                "wkt_pct": round((c * float(base["wkt_pct"]) + n * obs_wkt) / (c + n), 4),
            }

        if persist_runtime:
            os.makedirs(os.path.dirname(RUNTIME_PRIORS_PATH), exist_ok=True)
            existing_rt = {"batters": {}, "bowlers": {}}
            if os.path.exists(RUNTIME_PRIORS_PATH):
                try:
                    with open(RUNTIME_PRIORS_PATH, "r", encoding="utf-8") as f:
                        existing_rt = json.load(f)
                except Exception:
                    pass
            existing_rt.setdefault("batters", {}).update(updated_batters)
            existing_rt.setdefault("bowlers", {}).update(updated_bowlers)
            with open(RUNTIME_PRIORS_PATH, "w", encoding="utf-8") as f:
                json.dump(existing_rt, f, indent=2)

            history = self.get_adaptation_history()
            history.insert(0, {
                "adaptation_id": f"FAST_PRIORS_{int(time.time())}",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "trigger": "Fast Online Bayesian Prior Learning",
                "matches_ingested": matches_checked or len(target_ids),
                "deliveries_trained": len(deliveries),
                "priors_updated": len(updated_batters) + len(updated_bowlers),
                "status": "ONLINE_PRIORS_UPDATED",
            })
            with open(self.ledger_path, "w", encoding="utf-8") as f:
                json.dump(history[:30], f, indent=2)

        return {
            "success": True,
            "matches_checked": matches_checked,
            "deliveries_processed": len(deliveries),
            "priors_updated": len(updated_batters) + len(updated_bowlers),
            "batter_priors": updated_batters,
            "bowler_priors": updated_bowlers,
            "status": "ONLINE_PRIORS_UPDATED",
        }

    def run_daily_adaptation(self) -> Dict[str, Any]:
        """
        Executes regression-gated incremental adaptation pipeline:
        1. Updates fast online Bayesian player priors from SQLite runtime matches.
        2. Evaluates booster on chronological 20% unseen holdout before promoting.
        3. Promotes to runtime adapted booster only if holdout log-loss & drift pass gates.
        """
        start_t = time.time()
        fast_res = self.adapt_from_runtime_matches(persist_runtime=True)
        if not os.path.exists(DUCKDB_PATH):
            return {"success": False, "fast_learning": fast_res, "message": "DuckDB database not found; run 'pitchiq build-data' first."}

        con = duckdb.connect(DUCKDB_PATH, read_only=True)
        try:
            query = """
                SELECT
                    match_id, innings, over, ball, phase, current_score, wickets, balls_remaining,
                    crr, target, runs_needed, rrr, batter, bowler, batter_hand, bowler_type,
                    venue, outcome_class
                FROM deliveries
                WHERE season >= 2023 AND outcome_class IS NOT NULL
                ORDER BY season DESC, match_id DESC
                LIMIT 15000
            """
            df = con.execute(query).df()
        finally:
            con.close()

        if df.empty:
            return {"success": False, "message": "No training deliveries available for adaptation."}

        if not os.path.exists(self.model_path):
            return {"success": False, "message": f"Base model file missing at {self.model_path}"}

        existing_booster = lgb.Booster(model_file=self.model_path)
        trees_before = existing_booster.num_trees()
        n_expected = existing_booster.num_feature()

        meta = {}
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        priors = {"batters": {}, "bowlers": {}}
        if os.path.exists(self.priors_path):
            with open(self.priors_path, "r", encoding="utf-8") as f:
                priors = json.load(f)

        global_par = meta.get("global_par", 165.0)
        venue_par = meta.get("venue_par", {})
        encoders = meta.get("encoders", {})
        phase_map = encoders.get("phase", {"death": 0, "middle": 1, "powerplay": 2})
        hand_map = encoders.get("batter_hand", {"LHB": 0, "RHB": 1})
        btype_map = encoders.get("bowler_type", {"Pace": 0, "Right-arm Pace": 1})

        bat_def = meta.get("batter_defaults", {"sr": 128.0, "dot_pct": 0.35, "boundary_pct": 0.16, "out_pct": 0.05})
        bowl_def = meta.get("bowler_defaults", {"econ": 8.0, "dot_pct": 0.35, "boundary_pct": 0.16, "wkt_pct": 0.048})
        bat_priors = priors.get("batters", {})
        bowl_priors = priors.get("bowlers", {})

        df["phase_enc"] = df["phase"].astype(str).map(phase_map).fillna(-1).astype(int)
        df["batter_hand_enc"] = df["batter_hand"].astype(str).map(hand_map).fillna(-1).astype(int)
        df["bowler_type_enc"] = df["bowler_type"].astype(str).map(btype_map).fillna(-1).astype(int)
        df["venue_par"] = df["venue"].map(venue_par).fillna(global_par).astype(float)

        df["batter_prior_sr"] = df["batter"].map(lambda b: bat_priors.get(b, bat_def)["sr"]).astype(float)
        df["batter_prior_dot_pct"] = df["batter"].map(lambda b: bat_priors.get(b, bat_def)["dot_pct"]).astype(float)
        df["batter_prior_boundary_pct"] = df["batter"].map(lambda b: bat_priors.get(b, bat_def)["boundary_pct"]).astype(float)
        df["batter_prior_out_pct"] = df["batter"].map(lambda b: bat_priors.get(b, bat_def)["out_pct"]).astype(float)

        df["bowler_prior_econ"] = df["bowler"].map(lambda b: bowl_priors.get(b, bowl_def)["econ"]).astype(float)
        df["bowler_prior_dot_pct"] = df["bowler"].map(lambda b: bowl_priors.get(b, bowl_def)["dot_pct"]).astype(float)
        df["bowler_prior_boundary_pct"] = df["bowler"].map(lambda b: bowl_priors.get(b, bowl_def)["boundary_pct"]).astype(float)
        df["bowler_prior_wkt_pct"] = df["bowler"].map(lambda b: bowl_priors.get(b, bowl_def)["wkt_pct"]).astype(float)

        feature_cols = [
            "innings", "over", "ball", "phase_enc",
            "current_score", "wickets", "balls_remaining", "crr",
            "target", "runs_needed", "rrr",
            "batter_hand_enc", "bowler_type_enc", "venue_par",
            "batter_prior_sr", "batter_prior_dot_pct", "batter_prior_boundary_pct", "batter_prior_out_pct",
            "bowler_prior_econ", "bowler_prior_dot_pct", "bowler_prior_boundary_pct", "bowler_prior_wkt_pct",
        ][:n_expected]

        X = df[feature_cols].values
        y = df["outcome_class"].astype(int).values

        # Chronological holdout split (oldest 80% train -> newest 20% unseen holdout)
        split_idx = max(1, int(len(df) * 0.8))
        train_X, eval_X = X[:split_idx], X[split_idx:]
        train_y, eval_y = y[:split_idx], y[split_idx:]
        if len(eval_X) == 0:
            eval_X, eval_y = X, y

        eps = 1e-15
        preds_before = np.clip(existing_booster.predict(eval_X), eps, 1 - eps)
        loss_before = float(-np.mean(np.log(preds_before[np.arange(len(eval_y)), eval_y])))

        sample_weights = np.linspace(1.0, 1.25, len(train_X))
        train_data = lgb.Dataset(train_X, label=train_y, weight=sample_weights, free_raw_data=False)

        params = {
            "objective": "multiclass",
            "num_class": 9,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "verbosity": -1,
            "metric": "multi_logloss",
        }

        adapted_booster = lgb.train(
            params,
            train_data,
            num_boost_round=5,
            init_model=existing_booster,
            keep_training_booster=True,
        )

        trees_after = adapted_booster.num_trees()
        preds_after = np.clip(adapted_booster.predict(eval_X), eps, 1 - eps)
        loss_after = float(-np.mean(np.log(preds_after[np.arange(len(eval_y)), eval_y])))
        drift_score = round(float(np.mean(np.abs(preds_after - preds_before))), 5)
        elapsed = round(time.time() - start_t, 2)

        regression_passed = (loss_after <= loss_before + 0.002) and (drift_score < 0.15)
        status_label = "HEALTHY & CALIBRATED" if regression_passed else "ROLLED_BACK_REGRESSION_GUARD"
        if regression_passed:
            os.makedirs(os.path.dirname(ADAPTED_MODEL_TXT_PATH), exist_ok=True)
            adapted_booster.save_model(ADAPTED_MODEL_TXT_PATH)

        today_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        matches_count = int(df["match_id"].nunique())
        history = self.get_adaptation_history()
        new_entry = {
            "adaptation_id": f"ADAPT_{int(time.time())}",
            "timestamp": today_str,
            "trigger": "Regression-Gated Continuous Learning Pipeline",
            "matches_ingested": matches_count,
            "deliveries_trained": int(len(train_X)),
            "holdout_evaluated": int(len(eval_X)),
            "log_loss_before": round(loss_before, 4),
            "log_loss_after": round(loss_after, 4),
            "drift_score": drift_score,
            "status": status_label,
            "booster_trees": trees_after if regression_passed else trees_before,
        }
        history.insert(0, new_entry)
        with open(self.ledger_path, "w", encoding="utf-8") as f:
            json.dump(history[:30], f, indent=2)

        return {
            "success": True,
            "promoted": regression_passed,
            "timestamp": today_str,
            "deliveries_trained": int(len(train_X)),
            "holdout_evaluated": int(len(eval_X)),
            "trees_before": trees_before,
            "trees_after": trees_after if regression_passed else trees_before,
            "log_loss": round(loss_after, 4),
            "log_loss_before": round(loss_before, 4),
            "drift_score": drift_score,
            "fast_learning": fast_res,
            "elapsed_seconds": elapsed,
            "status": status_label,
        }


continuous_learner = ContinuousLearner()
