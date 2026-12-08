"""
Trains and evaluates the PitchIQ Limited-Overs Win-Probability Calibrator (IPL, T20, ODI).

Uses strict temporal splits:
- Collects validation checkpoints (2021 <= season <= 2023) and ALL/large unseen holdout
  checkpoints (season >= 2024: all 213 IPL, 260 T20, 220 ODI matches) from coupled
  PitchIQSimulator rollouts (n_sims=350).
- Inside validation (<=2023), runs 5-fold GroupKFold (by match_id) to select the best
  strictly monotone calibrator among Platt and regularized Beta without touching holdout.
- Evaluates LogLoss (with 500x match-clustered bootstrap 95% CI), Brier, and 10-bin ECE
  strictly out-of-sample on unseen >=2024 matches.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.engine.simulator import PitchIQSimulator
from pitchiq.models.train_models import _expected_calibration_error

DATA_DIR = REPO_ROOT / "pitchiq" / "data" / "processed"
SAVED_PATH = REPO_ROOT / "pitchiq" / "models" / "saved" / "winprob_calibrator.json"
REPORT_PATH = REPO_ROOT / "reports" / "winprob_calibration_report.json"
CACHE_PATH = REPO_ROOT / "reports" / "winprob_checkpoints_cache.parquet"

RANDOM_SEED = 42


def _collect_format_checkpoints(
    sim: PitchIQSimulator,
    fmt: str,
    deliv_file: str,
    match_file: str,
    checkpoint_overs: List[int],
    max_val_matches: int = 260,
    max_ho_matches: int = 260,
) -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / deliv_file)
    m_df = pd.read_parquet(DATA_DIR / match_file)
    winners = dict(zip(m_df["match_id"], m_df["winner"]))
    venues = dict(zip(m_df["match_id"], m_df["venue"]))

    df = df[df["innings"].isin([1, 2]) & df["over"].isin(checkpoint_overs)].copy()
    df["winner"] = df["match_id"].map(winners)
    df = df[df["winner"].notna() & (df["winner"] != "Tie/No Result") & ((df["winner"] == df["batting_team"]) | (df["winner"] == df["bowling_team"]))]
    df = df.sort_values(["season", "date", "match_id", "innings", "over", "ball"]).drop_duplicates(
        subset=["match_id", "innings", "over"]
    )

    val_mids = sorted(df[(df["season"] >= 2021) & (df["season"] <= 2023)]["match_id"].unique().tolist())
    ho_mids = sorted(df[df["season"] >= 2024]["match_id"].unique().tolist())

    rng = np.random.default_rng(RANDOM_SEED)
    if len(val_mids) > max_val_matches:
        val_mids = sorted(rng.choice(val_mids, size=max_val_matches, replace=False).tolist())
    if len(ho_mids) > max_ho_matches:
        ho_mids = sorted(rng.choice(ho_mids, size=max_ho_matches, replace=False).tolist())

    orig_cal = getattr(sim, "winprob_calibrator", {})
    sim.winprob_calibrator = {}
    max_balls = 300 if fmt == "ODI" else 120

    def _run_rows(target_mids: List[str], split_name: str) -> List[Dict[str, Any]]:
        sub = df[df["match_id"].isin(set(target_mids))]
        rows = []
        for idx, r in enumerate(sub.itertuples(index=False)):
            inn = int(r.innings)
            balls_rem = int(r.balls_remaining) if int(r.balls_remaining) > 0 else max(1, max_balls - (int(r.over) * 6 + int(r.ball)))
            tgt = int(r.target) if (inn == 2 and pd.notna(r.target) and int(r.target) > 0) else 0
            if inn == 2 and tgt <= 0:
                continue
            state = {
                "format": fmt,
                "innings": inn,
                "over": int(r.over),
                "ball": int(r.ball),
                "current_score": int(r.current_score),
                "wickets": int(r.wickets),
                "balls_remaining": balls_rem,
                "crr": float(r.crr),
                "target": tgt,
                "runs_needed": max(0, tgt - int(r.current_score)) if inn == 2 else 0,
                "rrr": float(r.rrr) if pd.notna(r.rrr) else 0.0,
                "venue": venues.get(r.match_id, r.venue),
                "batter": str(r.batter),
                "bowler": str(r.bowler),
                "batter_hand": str(r.batter_hand),
                "bowler_type": str(r.bowler_type),
            }
            res = sim.simulate_innings(state, n_sims=350, seed=RANDOM_SEED + idx)
            rows.append({
                "match_id": str(r.match_id),
                "split": split_name,
                "format": fmt,
                "innings": inn,
                "over": int(r.over),
                "p_raw": float(res["win_probability"]),
                "y": 1 if r.winner == r.batting_team else 0,
            })
        return rows

    try:
        rows = _run_rows(val_mids, "val") + _run_rows(ho_mids, "holdout")
    finally:
        sim.winprob_calibrator = orig_cal
    return pd.DataFrame(rows)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-3, 1.0 - 1e-3)
    return np.log(pc / (1.0 - pc))


def _beta_features(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-3, 1.0 - 1e-3)
    return np.column_stack([np.log(pc), np.log(1.0 - pc)])


def _fit_best_calibrator_cv(p_v: np.ndarray, y_v: np.ndarray, groups_v: np.ndarray) -> Tuple[str, Dict[str, Any]]:
    """Selects lowest match-grouped CV LogLoss calibrator strictly within validation set."""
    gkf = GroupKFold(n_splits=5)
    candidates = [
        ("platt_0.5", "platt", 0.5),
        ("platt_2.0", "platt", 2.0),
        ("beta_0.5", "beta", 0.5),
        ("beta_2.0", "beta", 2.0),
    ]
    best_name = "platt_2.0"
    best_kind = "platt"
    best_c = 2.0
    best_cv_ll = float("inf")

    for name, kind, c_val in candidates:
        X = _logit(p_v).reshape(-1, 1) if kind == "platt" else _beta_features(p_v)
        oof = np.empty(len(y_v), dtype=np.float64)
        for tr_i, te_i in gkf.split(X, y_v, groups_v):
            lr = LogisticRegression(C=c_val, max_iter=500, random_state=RANDOM_SEED)
            lr.fit(X[tr_i], y_v[tr_i])
            oof[te_i] = lr.predict_proba(X[te_i])[:, 1]
        cv_ll = float(log_loss(y_v, np.clip(oof, 1e-4, 1 - 1e-4)))
        if cv_ll < best_cv_ll:
            best_cv_ll = cv_ll
            best_name = name
            best_kind = kind
            best_c = c_val

    X_all = _logit(p_v).reshape(-1, 1) if best_kind == "platt" else _beta_features(p_v)
    lr_final = LogisticRegression(C=best_c, max_iter=500, random_state=RANDOM_SEED)
    lr_final.fit(X_all, y_v)
    if best_kind == "platt":
        return best_name, {
            "method": "platt",
            "a": round(max(0.25, float(lr_final.coef_[0][0])), 5),
            "b": round(float(lr_final.intercept_[0]), 5),
        }
    return best_name, {
        "method": "beta",
        "w_pos": round(max(0.05, float(lr_final.coef_[0][0])), 5),
        "w_neg": round(min(-0.05, float(lr_final.coef_[0][1])), 5),
        "b": round(float(lr_final.intercept_[0]), 5),
    }


def _apply_cal(p: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    pc = np.clip(p, 1e-3, 1.0 - 1e-3)
    if params.get("method") == "beta":
        z = params["w_pos"] * np.log(pc) + params["w_neg"] * np.log(1.0 - pc) + params["b"]
    else:
        z = params["a"] * np.log(pc / (1.0 - pc)) + params["b"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))


def _cluster_bootstrap_delta_ll(match_ids: np.ndarray, y: np.ndarray, p_cal: np.ndarray, p_raw: np.ndarray, n_boot: int = 500) -> Tuple[float, float]:
    eps = 1e-12
    pc = np.clip(p_cal, eps, 1.0 - eps)
    pr = np.clip(p_raw, eps, 1.0 - eps)
    df = pd.DataFrame({
        "match_id": match_ids,
        "ll_cal": -(y * np.log(pc) + (1 - y) * np.log(1 - pc)),
        "ll_raw": -(y * np.log(pr) + (1 - y) * np.log(1 - pr)),
    })
    per_m = df.groupby("match_id")[["ll_cal", "ll_raw"]].mean().values
    rng = np.random.default_rng(RANDOM_SEED)
    deltas = np.empty(n_boot, dtype=np.float64)
    n_m = len(per_m)
    for i in range(n_boot):
        s = per_m[rng.integers(0, n_m, size=n_m)]
        deltas[i] = float(np.mean(s[:, 0]) - np.mean(s[:, 1]))
    return round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)


def train_calibrator(use_cache: bool = True) -> Dict[str, Any]:
    configs = [
        ("IPL", "deliveries.parquet", "matches.parquet", [0, 5, 10, 15], 220, 220),
        ("T20", "deliveries_t20.parquet", "matches_t20.parquet", [0, 5, 10, 15], 260, 260),
        ("ODI", "deliveries_odi.parquet", "matches_odi.parquet", [0, 10, 20, 30, 40], 220, 220),
    ]

    if use_cache and CACHE_PATH.exists():
        all_df = pd.read_parquet(CACHE_PATH)
    else:
        sim = PitchIQSimulator()
        parts = []
        for fmt, dfile, mfile, overs, m_val, m_ho in configs:
            parts.append(_collect_format_checkpoints(sim, fmt, dfile, mfile, overs, m_val, m_ho))
        all_df = pd.concat(parts, ignore_index=True)
        os.makedirs(CACHE_PATH.parent, exist_ok=True)
        all_df.to_parquet(CACHE_PATH, index=False)

    calibrators: Dict[str, Dict[str, Any]] = {}
    eval_report: Dict[str, Any] = {}
    all_passed = True

    for fmt, _, _, _, _, _ in configs:
        sub_fmt = all_df[all_df["format"] == fmt]
        val_df = sub_fmt[sub_fmt["split"] == "val"]
        ho_df = sub_fmt[sub_fmt["split"] == "holdout"]
        ho_preds = np.empty(len(ho_df), dtype=np.float64)
        selected_methods = {}

        for inn in (1, 2):
            v_sub = val_df[val_df["innings"] == inn]
            h_mask = (ho_df["innings"] == inn).values
            h_sub = ho_df[h_mask]
            p_raw_h = h_sub["p_raw"].values

            if len(v_sub) >= 60 and v_sub["y"].nunique() == 2 and v_sub["match_id"].nunique() >= 5:
                chosen_name, params = _fit_best_calibrator_cv(
                    v_sub["p_raw"].values, v_sub["y"].values, v_sub["match_id"].values
                )
            else:
                chosen_name, params = "identity", {"method": "platt", "a": 1.0, "b": 0.0}
            selected_methods[str(inn)] = chosen_name
            calibrators[f"{fmt}_{inn}"] = params
            ho_preds[h_mask] = _apply_cal(p_raw_h, params)

        y_ho = ho_df["y"].values
        p_raw_ho = ho_df["p_raw"].values
        raw_ll = float(log_loss(y_ho, np.clip(p_raw_ho, 1e-4, 1 - 1e-4)))
        cal_ll = float(log_loss(y_ho, np.clip(ho_preds, 1e-4, 1 - 1e-4)))
        raw_brier = float(brier_score_loss(y_ho, p_raw_ho))
        cal_brier = float(brier_score_loss(y_ho, ho_preds))
        raw_ece = float(_expected_calibration_error(y_ho, p_raw_ho)) * 100.0
        cal_ece = float(_expected_calibration_error(y_ho, ho_preds)) * 100.0
        ci_lo, ci_hi = _cluster_bootstrap_delta_ll(ho_df["match_id"].values, y_ho, ho_preds, p_raw_ho)

        passed = (cal_ll <= raw_ll) and (cal_ece < 5.0)
        if not passed:
            all_passed = False

        eval_report[fmt] = {
            "val_matches": int(val_df["match_id"].nunique()),
            "val_checkpoints": int(len(val_df)),
            "holdout_matches": int(ho_df["match_id"].nunique()),
            "holdout_checkpoints": int(len(ho_df)),
            "cv_selected": selected_methods,
            "raw_logloss": round(raw_ll, 4),
            "calibrated_logloss": round(cal_ll, 4),
            "logloss_delta": round(cal_ll - raw_ll, 4),
            "logloss_delta_95ci_cluster": [ci_lo, ci_hi],
            "raw_brier": round(raw_brier, 4),
            "calibrated_brier": round(cal_brier, 4),
            "raw_ece_pct": round(raw_ece, 2),
            "calibrated_ece_pct": round(cal_ece, 2),
            "pass": passed,
        }
        print(
            f"[WinProb Calibrator {fmt}] ho_matches={eval_report[fmt]['holdout_matches']} | "
            f"LogLoss {raw_ll:.4f} -> {cal_ll:.4f} (CI {ci_lo}..{ci_hi}) | "
            f"Brier {raw_brier:.4f} -> {cal_brier:.4f} | "
            f"ECE {raw_ece:.2f}% -> {cal_ece:.2f}% | cv={selected_methods} | pass={passed}"
        )

    os.makedirs(SAVED_PATH.parent, exist_ok=True)
    with open(SAVED_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "0.4.0",
                "trained_at": datetime.now().isoformat(),
                "calibrators": calibrators,
            },
            f,
            indent=2,
        )

    full_report = {
        "generated_at": datetime.now().isoformat(),
        "formats": eval_report,
        "all_passed": all_passed,
    }
    os.makedirs(REPORT_PATH.parent, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    return full_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recollect", action="store_true")
    args = parser.parse_args()
    rep = train_calibrator(use_cache=not args.recollect)
    raise SystemExit(0 if rep["all_passed"] else 1)
