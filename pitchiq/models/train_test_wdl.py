"""
Trains and evaluates the PitchIQ Calibrated Test Match Win/Draw/Loss LightGBM Model.

Strict causal chronological splits on Cricsheet Test archive (929 matches, 1.78M balls):
- Train: season <= 2021
- Validation (early stopping + temperature scaling): 2022 <= season <= 2023
- Unseen Holdout Evaluation: season >= 2024

Outputs native LightGBM text booster (`test_wdl_model.txt`), metadata/calibration JSON
(`test_wdl_meta.json`), and evaluation report (`reports/test_wdl_report.json`).
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, log_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "pitchiq" / "data" / "processed"
SAVED_DIR = REPO_ROOT / "pitchiq" / "models" / "saved"
REPORT_PATH = REPO_ROOT / "reports" / "test_wdl_report.json"

TEST_WDL_FEATURES = [
    "innings",
    "cum_match_balls",
    "approx_day",
    "approx_session",
    "balls_remaining_match",
    "current_score",
    "wickets",
    "innings_balls",
    "crr",
    "batting_lead",
    "is_chasing_4th",
    "target_remaining",
    "req_runs_per_wicket_rem",
    "req_run_rate_4th",
    "venue_draw_rate",
]

CLASSES = ["BAT_WIN", "DRAW", "BAT_LOSS"]
RANDOM_SEED = 42


def _compute_causal_venue_draw_rates(matches_df: pd.DataFrame, m_prior: float = 10.0) -> Tuple[pd.DataFrame, float, Dict[str, float]]:
    """Computes strictly past-season venue draw rates with Empirical-Bayes shrinkage."""
    m = matches_df.sort_values(["season", "date", "match_id"]).copy()
    m["is_draw"] = (m["winner"] == "Tie/No Result").astype(float)
    train_base = m[m["season"] <= 2021]
    default_draw = float(train_base["is_draw"].mean()) if not train_base.empty else float(m["is_draw"].mean())

    # Aggregate counts per (venue, season) strictly prior to target season
    vs = m.groupby(["venue", "season"], as_index=False).agg(n=("is_draw", "count"), d=("is_draw", "sum"))
    vs = vs.sort_values(["venue", "season"])
    vs["cum_n_before"] = vs.groupby("venue")["n"].cumsum() - vs["n"]
    vs["cum_d_before"] = vs.groupby("venue")["d"].cumsum() - vs["d"]
    vs["venue_draw_rate"] = (vs["cum_d_before"] + m_prior * default_draw) / (vs["cum_n_before"] + m_prior)

    latest_v = m.groupby("venue", as_index=False).agg(n=("is_draw", "count"), d=("is_draw", "sum"))
    latest_map = {
        str(row["venue"]): round(float((row["d"] + m_prior * default_draw) / (row["n"] + m_prior)), 4)
        for _, row in latest_v.iterrows()
    }
    return vs[["venue", "season", "venue_draw_rate"]], round(default_draw, 4), latest_map


def build_test_checkpoints() -> Tuple[pd.DataFrame, float, Dict[str, float]]:
    dt = pd.read_parquet(DATA_DIR / "deliveries_test.parquet")
    mt = pd.read_parquet(DATA_DIR / "matches_test.parquet")

    venue_season_rates, default_draw, latest_venue_map = _compute_causal_venue_draw_rates(mt)

    dt = dt.sort_values(["match_id", "innings", "over", "ball"]).reset_index(drop=True)
    m_meta = mt[["match_id", "team1", "team2", "winner", "venue", "season"]].drop_duplicates("match_id")
    dt = dt.merge(m_meta, on="match_id", how="inner", suffixes=("", "_m"))
    if "venue_m" in dt.columns:
        dt["venue"] = dt["venue_m"].fillna(dt["venue"])
        dt.drop(columns=["venue_m"], inplace=True)
    if "season_m" in dt.columns:
        dt["season"] = dt["season_m"].fillna(dt["season"])
        dt.drop(columns=["season_m"], inplace=True)

    # Vectorized cumulative runs for team1 vs team2 across all 4 innings (handles follow-ons naturally)
    is_t1 = (dt["batting_team"] == dt["team1"]).values
    tr = dt["total_runs"].astype(np.float64).values
    dt["_t1_runs"] = np.where(is_t1, tr, 0.0)
    dt["_t2_runs"] = np.where(~is_t1, tr, 0.0)
    t1_cum = dt.groupby("match_id")["_t1_runs"].cumsum().values
    t2_cum = dt.groupby("match_id")["_t2_runs"].cumsum().values
    dt["batting_lead"] = np.where(is_t1, t1_cum - t2_cum, t2_cum - t1_cum)

    dt["cum_match_balls"] = dt.groupby("match_id").cumcount().values + 1
    dt["innings_balls"] = dt.groupby(["match_id", "innings"]).cumcount().values + 1

    # Subsample evenly every 18 legal indices + wicket deliveries to avoid adjacent-ball correlation bloat
    keep_mask = ((dt["innings_balls"] % 18) == 1) | (dt["is_wicket"] == 1)
    cp = dt.loc[keep_mask].copy()

    cp["approx_day"] = np.minimum(5, 1 + (cp["cum_match_balls"].values // 540)).astype(np.int32)
    cp["approx_session"] = np.minimum(3, 1 + (cp["cum_match_balls"].values % 540) // 180).astype(np.int32)
    cp["balls_remaining_match"] = np.maximum(0, 2700 - cp["cum_match_balls"].values).astype(np.int32)
    cp["is_chasing_4th"] = ((cp["innings"] == 4) & (cp["batting_lead"] < 1)).astype(np.int32)
    cp["target_remaining"] = np.where(cp["is_chasing_4th"] == 1, np.maximum(1, 1 - cp["batting_lead"]), 0.0)
    wkts_rem = np.maximum(1.0, 10.0 - cp["wickets"].values)
    cp["req_runs_per_wicket_rem"] = np.where(cp["is_chasing_4th"] == 1, cp["target_remaining"].values / wkts_rem, 0.0)
    overs_rem_m = np.maximum(1.0, cp["balls_remaining_match"].values / 6.0)
    cp["req_run_rate_4th"] = np.where(cp["is_chasing_4th"] == 1, cp["target_remaining"].values / overs_rem_m, 0.0)

    cp = cp.merge(venue_season_rates, on=["venue", "season"], how="left")
    cp["venue_draw_rate"] = cp["venue_draw_rate"].fillna(default_draw)

    # Target: 0 = BAT_WIN, 1 = DRAW, 2 = BAT_LOSS
    cp["target"] = np.where(
        cp["winner"] == "Tie/No Result",
        1,
        np.where(cp["winner"] == cp["batting_team"], 0, 2),
    ).astype(np.int32)

    return cp, default_draw, latest_venue_map


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _multiclass_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Top-label confidence ECE across n_bins."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    one_hot = np.eye(probs.shape[1])[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def _cluster_bootstrap_delta_ll(
    match_ids: np.ndarray, y_true: np.ndarray, model_probs: np.ndarray, base_probs: np.ndarray, n_boot: int = 500
) -> Tuple[float, float]:
    df = pd.DataFrame({
        "match_id": match_ids,
        "y": y_true,
        "ll_model": -np.log(np.clip(model_probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)),
        "ll_base": -np.log(np.clip(base_probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)),
    })
    per_m = df.groupby("match_id")[["ll_model", "ll_base"]].mean().values
    rng = np.random.default_rng(RANDOM_SEED)
    n_m = len(per_m)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_m, size=n_m)
        s = per_m[idx]
        deltas[i] = float(np.mean(s[:, 0]) - np.mean(s[:, 1]))
    return round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)


def train_and_evaluate() -> Dict[str, Any]:
    cp, default_draw, latest_venue_map = build_test_checkpoints()

    tr_df = cp[cp["season"] <= 2021]
    va_df = cp[(cp["season"] >= 2022) & (cp["season"] <= 2023)]
    ho_df = cp[cp["season"] >= 2024]

    X_tr, y_tr = tr_df[TEST_WDL_FEATURES].values, tr_df["target"].values
    X_va, y_va = va_df[TEST_WDL_FEATURES].values, va_df["target"].values
    X_ho, y_ho = ho_df[TEST_WDL_FEATURES].values, ho_df["target"].values

    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=TEST_WDL_FEATURES)
    dval = lgb.Dataset(X_va, label=y_va, feature_name=TEST_WDL_FEATURES, reference=dtrain)

    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "seed": RANDOM_SEED,
        "verbose": -1,
    }

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=1200,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    # Temperature scaling fit strictly on validation (2022-2023) raw margins
    va_raw = booster.predict(X_va, raw_score=True)

    def _nll(temp: float) -> float:
        p = _softmax_2d(va_raw / max(0.05, temp))
        return float(log_loss(y_va, p, labels=[0, 1, 2]))

    res = minimize_scalar(_nll, bounds=(0.3, 4.0), method="bounded")
    temperature = round(float(res.x), 4)

    # Evaluate on unseen >=2024 holdout
    ho_raw = booster.predict(X_ho, raw_score=True)
    ho_probs = _softmax_2d(ho_raw / temperature)

    # Historical training-class prior baseline
    counts = np.bincount(y_tr, minlength=3)
    tr_priors = counts / np.sum(counts)
    base_probs = np.tile(tr_priors, (len(y_ho), 1))

    ho_ll = float(log_loss(y_ho, ho_probs, labels=[0, 1, 2]))
    base_ll = float(log_loss(y_ho, base_probs, labels=[0, 1, 2]))
    ho_brier = _multiclass_brier(y_ho, ho_probs)
    base_brier = _multiclass_brier(y_ho, base_probs)
    ho_acc = float(accuracy_score(y_ho, np.argmax(ho_probs, axis=1)))
    ho_ece = _multiclass_ece(y_ho, ho_probs)
    ci_lo, ci_hi = _cluster_bootstrap_delta_ll(ho_df["match_id"].values, y_ho, ho_probs, base_probs)

    gates = {
        "beats_baseline_logloss": ho_ll < base_ll and ci_hi < 0.0,
        "ece_lt_5_pct": ho_ece < 0.05,
        "all_passed": (ho_ll < base_ll and ci_hi < 0.0 and ho_ece < 0.05),
    }

    os.makedirs(SAVED_DIR, exist_ok=True)
    model_path = SAVED_DIR / "test_wdl_model.txt"
    meta_path = SAVED_DIR / "test_wdl_meta.json"
    booster.save_model(str(model_path))

    meta = {
        "model_version": "0.1.0",
        "trained_at": datetime.now().isoformat(),
        "best_iteration": int(booster.best_iteration),
        "features": TEST_WDL_FEATURES,
        "classes": CLASSES,
        "temperature": temperature,
        "default_draw_rate": default_draw,
        "venue_draw_rates": latest_venue_map,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    report = {
        "generated_at": datetime.now().isoformat(),
        "splits": {
            "train_matches": int(tr_df["match_id"].nunique()),
            "train_checkpoints": int(len(tr_df)),
            "val_matches": int(va_df["match_id"].nunique()),
            "val_checkpoints": int(len(va_df)),
            "holdout_matches": int(ho_df["match_id"].nunique()),
            "holdout_checkpoints": int(len(ho_df)),
        },
        "temperature": temperature,
        "holdout_metrics": {
            "model_logloss": round(ho_ll, 4),
            "baseline_logloss": round(base_ll, 4),
            "logloss_delta": round(ho_ll - base_ll, 4),
            "logloss_delta_95ci_cluster": [ci_lo, ci_hi],
            "model_multiclass_brier": round(ho_brier, 4),
            "baseline_multiclass_brier": round(base_brier, 4),
            "accuracy_pct": round(ho_acc * 100.0, 2),
            "ece_pct": round(ho_ece * 100.0, 2),
        },
        "gates": gates,
    }
    os.makedirs(REPORT_PATH.parent, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[Test WDL Model] holdout_matches={report['splits']['holdout_matches']} "
        f"checkpoints={report['splits']['holdout_checkpoints']} | "
        f"LogLoss={report['holdout_metrics']['model_logloss']} vs base={report['holdout_metrics']['baseline_logloss']} "
        f"(CI {ci_lo}..{ci_hi}) | ECE={report['holdout_metrics']['ece_pct']}% | Acc={report['holdout_metrics']['accuracy_pct']}% | pass={gates['all_passed']}"
    )
    return report


if __name__ == "__main__":
    rep = train_and_evaluate()
    raise SystemExit(0 if rep["gates"]["all_passed"] else 1)
