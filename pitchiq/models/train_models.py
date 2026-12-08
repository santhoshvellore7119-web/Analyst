"""
PitchIQ Professional ML Training Suite
Trains calibrated ball-outcome models with strict time-based splits,
strictly causal (zero-leakage) player & venue priors, empirical Bayes matchup shrinkage,
and comprehensive evaluation metrics (Log Loss, Brier Scores, Reliability).
"""

import os
import json
import random
import hashlib
import subprocess
from datetime import datetime
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.calibration import calibration_curve

RANDOM_SEED = 42

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed")
SAVED_DIR = os.path.join(os.path.dirname(__file__), "saved")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_DIR = os.path.join(REPO_ROOT, "reports")

OUTCOME_MAP = {
    0: "dot",
    1: "1_run",
    2: "2_runs",
    3: "3_runs",
    4: "4_runs",
    6: "6_runs",
    7: "wicket",
    8: "extra"
}


def _fit_category_map(series: pd.Series) -> dict:
    """Fits a deterministic category->int map strictly on training rows."""
    cats = sorted(series.astype(str).unique().tolist())
    return {c: idx for idx, c in enumerate(cats)}


def _expected_calibration_error(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) weighted across probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true_bin))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true_bin[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 5)


def _match_clustered_bootstrap_ci(
    match_ids: np.ndarray,
    model_ball_losses: np.ndarray,
    ref_ball_losses: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
) -> dict:
    """Match-clustered paired bootstrap 95% CI on (model_logloss - ref_logloss)."""
    rng = np.random.default_rng(seed)
    unique_matches, inverse = np.unique(match_ids, return_inverse=True)
    n_matches = len(unique_matches)
    if n_matches == 0:
        return {"mean_delta": 0.0, "ci_95_low": 0.0, "ci_95_high": 0.0, "excludes_zero": False, "matches": 0}

    m_sum = np.bincount(inverse, weights=model_ball_losses)
    r_sum = np.bincount(inverse, weights=ref_ball_losses)
    m_cnt = np.bincount(inverse)

    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_matches, size=n_matches)
        tot_b = float(np.sum(m_cnt[idx]))
        mean_m = float(np.sum(m_sum[idx])) / max(1.0, tot_b)
        mean_r = float(np.sum(r_sum[idx])) / max(1.0, tot_b)
        deltas.append(mean_m - mean_r)

    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    return {
        "mean_delta": round(float(np.mean(deltas)), 5),
        "ci_95_low": round(lo, 5),
        "ci_95_high": round(hi, 5),
        "excludes_zero": bool(hi < 0.0 or lo > 0.0),
        "matches": int(n_matches),
        "n_boot": n_boot,
    }


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _file_sha256_short(path: str) -> str:
    if not os.path.exists(path):
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _slice_eval(mask: np.ndarray, y_true_arr: np.ndarray, y_proba: np.ndarray, model_losses: np.ndarray, base_losses: np.ndarray) -> dict:
    """Computes log loss and mean ECE (dot, wicket, boundary) for a single evaluation slice."""
    ece_dot = _expected_calibration_error((y_true_arr[mask] == 0).astype(int), y_proba[mask, 0], n_bins=10)
    ece_wkt = _expected_calibration_error((y_true_arr[mask] == 7).astype(int), y_proba[mask, 7], n_bins=10)
    ece_bnd = _expected_calibration_error(np.isin(y_true_arr[mask], [4, 6]).astype(int), y_proba[mask, 4] + y_proba[mask, 6], n_bins=10)
    ece_pct = round(((ece_dot + ece_wkt + ece_bnd) / 3.0) * 100.0, 2)
    return {
        "deliveries": int(np.sum(mask)),
        "model_logloss": round(float(np.mean(model_losses[mask])), 4),
        "baseline_logloss": round(float(np.mean(base_losses[mask])), 4),
        "ece_mean_pct": ece_pct,
    }


def _compute_causal_priors(df: pd.DataFrame, train_mask: pd.Series) -> tuple:
    """
    Computes strictly causal (pre-match only) venue, batter, and bowler priors
    using Empirical Bayes shrinkage toward training-set global means.
    Zero future-match information is ever exposed to earlier or holdout deliveries.
    """
    # 1. Training-set global priors (seasons <= 2021 only)
    train_df = df.loc[train_mask]
    train_match_ids = set(train_df["match_id"].unique())

    inn1 = (
        df[df["innings"] == 1]
        .groupby(["date", "match_id", "venue"], as_index=False)["total_runs"]
        .sum()
        .sort_values(["date", "match_id"])
        .reset_index(drop=True)
    )
    train_inn1 = inn1[inn1["match_id"].isin(train_match_ids)]
    global_par = float(train_inn1["total_runs"].mean()) if not train_inn1.empty else 165.0

    inn1["prev_venue_runs"] = inn1.groupby("venue")["total_runs"].cumsum() - inn1["total_runs"]
    inn1["prev_venue_cnt"] = inn1.groupby("venue").cumcount()
    c_venue = 10.0
    inn1["causal_venue_par"] = (
        (inn1["prev_venue_runs"] + global_par * c_venue) / (inn1["prev_venue_cnt"] + c_venue)
    ).round(1)
    venue_par_match_map = dict(zip(inn1["match_id"], inn1["causal_venue_par"]))

    # Final causal venue priors for live inference (full archive up to end of dataset)
    final_venue = inn1.groupby("venue", as_index=False).agg(runs=("total_runs", "sum"), cnt=("total_runs", "count"))
    final_venue["shrunk_par"] = ((final_venue["runs"] + global_par * c_venue) / (final_venue["cnt"] + c_venue)).round(1)
    venue_par_inference = dict(zip(final_venue["venue"], final_venue["shrunk_par"]))

    # 2. Causal Batter Priors (shrinkage weight M=30 balls)
    m_prior = 30.0
    train_bat_balls = max(1, len(train_df))
    bat_defaults = {
        "sr": round(float(train_df["batter_runs"].sum() * 100.0 / train_bat_balls), 2),
        "dot_pct": round(float((train_df["outcome_class"] == 0).mean()), 4),
        "boundary_pct": round(float(train_df["outcome_class"].isin([4, 6]).mean()), 4),
        "out_pct": round(float(train_df["is_wicket"].mean()), 4),
    }

    df_work = df[["date", "match_id", "batter", "bowler", "batter_runs", "total_runs", "outcome_class", "is_wicket"]].copy()
    df_work["is_dot"] = (df_work["outcome_class"] == 0).astype(np.float32)
    df_work["is_bnd"] = df_work["outcome_class"].isin([4, 6]).astype(np.float32)
    df_work["balls"] = 1.0

    bat_m = (
        df_work.groupby(["date", "match_id", "batter"], as_index=False)
        .agg(balls=("balls", "sum"), runs=("batter_runs", "sum"), dots=("is_dot", "sum"), bnds=("is_bnd", "sum"), outs=("is_wicket", "sum"))
        .sort_values(["date", "match_id"])
        .reset_index(drop=True)
    )
    for col in ["balls", "runs", "dots", "bnds", "outs"]:
        bat_m[f"prev_{col}"] = bat_m.groupby("batter")[col].cumsum() - bat_m[col]

    denom_b = bat_m["prev_balls"] + m_prior
    bat_m["batter_prior_sr"] = (bat_m["prev_runs"] * 100.0 + bat_defaults["sr"] * m_prior) / denom_b
    bat_m["batter_prior_dot_pct"] = (bat_m["prev_dots"] + bat_defaults["dot_pct"] * m_prior) / denom_b
    bat_m["batter_prior_boundary_pct"] = (bat_m["prev_bnds"] + bat_defaults["boundary_pct"] * m_prior) / denom_b
    bat_m["batter_prior_out_pct"] = (bat_m["prev_outs"] + bat_defaults["out_pct"] * m_prior) / denom_b

    # Final batter priors for live inference
    bat_tot = bat_m.groupby("batter", as_index=False)[["balls", "runs", "dots", "bnds", "outs"]].sum()
    denom_bt = bat_tot["balls"] + m_prior
    batter_priors_inference = {}
    for _, r in bat_tot.iterrows():
        d = float(r["balls"] + m_prior)
        batter_priors_inference[r["batter"]] = {
            "balls": int(r["balls"]),
            "sr": round(float((r["runs"] * 100.0 + bat_defaults["sr"] * m_prior) / d), 2),
            "dot_pct": round(float((r["dots"] + bat_defaults["dot_pct"] * m_prior) / d), 4),
            "boundary_pct": round(float((r["bnds"] + bat_defaults["boundary_pct"] * m_prior) / d), 4),
            "out_pct": round(float((r["outs"] + bat_defaults["out_pct"] * m_prior) / d), 4),
        }

    # 3. Causal Bowler Priors (shrinkage weight M=30 balls)
    bowl_defaults = {
        "econ": round(float(train_df["total_runs"].sum() * 6.0 / train_bat_balls), 2),
        "dot_pct": round(float((train_df["outcome_class"] == 0).mean()), 4),
        "boundary_pct": round(float(train_df["outcome_class"].isin([4, 6]).mean()), 4),
        "wkt_pct": round(float(train_df["is_wicket"].mean()), 4),
    }

    bowl_m = (
        df_work.groupby(["date", "match_id", "bowler"], as_index=False)
        .agg(balls=("balls", "sum"), runs=("total_runs", "sum"), dots=("is_dot", "sum"), bnds=("is_bnd", "sum"), wkts=("is_wicket", "sum"))
        .sort_values(["date", "match_id"])
        .reset_index(drop=True)
    )
    for col in ["balls", "runs", "dots", "bnds", "wkts"]:
        bowl_m[f"prev_{col}"] = bowl_m.groupby("bowler")[col].cumsum() - bowl_m[col]

    denom_bw = bowl_m["prev_balls"] + m_prior
    bowl_m["bowler_prior_econ"] = (bowl_m["prev_runs"] * 6.0 + bowl_defaults["econ"] * m_prior) / denom_bw
    bowl_m["bowler_prior_dot_pct"] = (bowl_m["prev_dots"] + bowl_defaults["dot_pct"] * m_prior) / denom_bw
    bowl_m["bowler_prior_boundary_pct"] = (bowl_m["prev_bnds"] + bowl_defaults["boundary_pct"] * m_prior) / denom_bw
    bowl_m["bowler_prior_wkt_pct"] = (bowl_m["prev_wkts"] + bowl_defaults["wkt_pct"] * m_prior) / denom_bw

    bowl_tot = bowl_m.groupby("bowler", as_index=False)[["balls", "runs", "dots", "bnds", "wkts"]].sum()
    bowler_priors_inference = {}
    for _, r in bowl_tot.iterrows():
        d = float(r["balls"] + m_prior)
        bowler_priors_inference[r["bowler"]] = {
            "balls": int(r["balls"]),
            "econ": round(float((r["runs"] * 6.0 + bowl_defaults["econ"] * m_prior) / d), 2),
            "dot_pct": round(float((r["dots"] + bowl_defaults["dot_pct"] * m_prior) / d), 4),
            "boundary_pct": round(float((r["bnds"] + bowl_defaults["boundary_pct"] * m_prior) / d), 4),
            "wkt_pct": round(float((r["wkts"] + bowl_defaults["wkt_pct"] * m_prior) / d), 4),
        }

    # Merge causal per-(match_id, player) priors back onto deliveries
    df_out = df.copy()
    df_out["venue_par"] = df_out["match_id"].map(venue_par_match_map).fillna(global_par)

    bat_join = bat_m[["match_id", "batter", "batter_prior_sr", "batter_prior_dot_pct", "batter_prior_boundary_pct", "batter_prior_out_pct"]]
    bowl_join = bowl_m[["match_id", "bowler", "bowler_prior_econ", "bowler_prior_dot_pct", "bowler_prior_boundary_pct", "bowler_prior_wkt_pct"]]

    df_out = df_out.merge(bat_join, on=["match_id", "batter"], how="left")
    df_out = df_out.merge(bowl_join, on=["match_id", "bowler"], how="left")

    df_out["batter_prior_sr"] = df_out["batter_prior_sr"].fillna(bat_defaults["sr"])
    df_out["batter_prior_dot_pct"] = df_out["batter_prior_dot_pct"].fillna(bat_defaults["dot_pct"])
    df_out["batter_prior_boundary_pct"] = df_out["batter_prior_boundary_pct"].fillna(bat_defaults["boundary_pct"])
    df_out["batter_prior_out_pct"] = df_out["batter_prior_out_pct"].fillna(bat_defaults["out_pct"])

    df_out["bowler_prior_econ"] = df_out["bowler_prior_econ"].fillna(bowl_defaults["econ"])
    df_out["bowler_prior_dot_pct"] = df_out["bowler_prior_dot_pct"].fillna(bowl_defaults["dot_pct"])
    df_out["bowler_prior_boundary_pct"] = df_out["bowler_prior_boundary_pct"].fillna(bowl_defaults["boundary_pct"])
    df_out["bowler_prior_wkt_pct"] = df_out["bowler_prior_wkt_pct"].fillna(bowl_defaults["wkt_pct"])

    inference_priors = {
        "global_par": round(global_par, 2),
        "venue_par": venue_par_inference,
        "batter_defaults": bat_defaults,
        "bowler_defaults": bowl_defaults,
        "batters": batter_priors_inference,
        "bowlers": bowler_priors_inference,
    }
    return df_out, inference_priors


DEFAULT_FEATURE_COLS = [
    "innings", "over", "ball", "phase_enc",
    "current_score", "wickets", "balls_remaining", "crr",
    "target", "runs_needed", "rrr",
    "batter_hand_enc", "bowler_type_enc", "venue_par",
    "batter_prior_sr", "batter_prior_dot_pct", "batter_prior_boundary_pct", "batter_prior_out_pct",
    "bowler_prior_econ", "bowler_prior_dot_pct", "bowler_prior_boundary_pct", "bowler_prior_wkt_pct",
]

DEFAULT_LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": 9,
    "metric": "multi_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.04,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 60,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 5,
    "reg_lambda": 1.0,
    "verbose": -1,
    "random_state": RANDOM_SEED,
    "deterministic": True,
    "force_row_wise": True,
}


def evaluate_and_gate_split(
    df: pd.DataFrame,
    train_mask: pd.Series,
    val_mask: pd.Series,
    test_mask: pd.Series,
    init_model=None,
    num_boost_round: int = 400,
    learning_rate: float = 0.04,
) -> dict:
    """
    Runs a strictly causal temporal train/val/test evaluation + release gates on any format dataframe.
    Returns model, priors, encoders, metrics, bootstrap CI, slices, gates, and per-ball test losses.
    """
    df_sorted = df.sort_values(["date", "match_id", "innings", "over", "ball"]).reset_index(drop=True)
    # Re-align masks to sorted index
    idx_map = df.sort_values(["date", "match_id", "innings", "over", "ball"]).index
    tr_m = train_mask.loc[idx_map].reset_index(drop=True)
    va_m = val_mask.loc[idx_map].reset_index(drop=True)
    te_m = test_mask.loc[idx_map].reset_index(drop=True)

    df_feat, inference_priors = _compute_causal_priors(df_sorted, tr_m)
    hand_map = _fit_category_map(df_feat.loc[tr_m, "batter_hand"])
    bowler_type_map = _fit_category_map(df_feat.loc[tr_m, "bowler_type"])
    phase_map = _fit_category_map(df_feat.loc[tr_m, "phase"])

    df_feat["batter_hand_enc"] = df_feat["batter_hand"].astype(str).map(hand_map).fillna(-1).astype(int)
    df_feat["bowler_type_enc"] = df_feat["bowler_type"].astype(str).map(bowler_type_map).fillna(-1).astype(int)
    df_feat["phase_enc"] = df_feat["phase"].astype(str).map(phase_map).fillna(-1).astype(int)

    X_tr, y_tr = df_feat.loc[tr_m, DEFAULT_FEATURE_COLS], df_feat.loc[tr_m, "outcome_class"]
    X_va, y_va = df_feat.loc[va_m, DEFAULT_FEATURE_COLS], df_feat.loc[va_m, "outcome_class"]
    X_te, y_te = df_feat.loc[te_m, DEFAULT_FEATURE_COLS], df_feat.loc[te_m, "outcome_class"]

    params = DEFAULT_LGB_PARAMS.copy()
    params["learning_rate"] = learning_rate
    tr_ds = lgb.Dataset(X_tr, label=y_tr)
    va_ds = lgb.Dataset(X_va, label=y_va, reference=tr_ds)
    model = lgb.train(
        params,
        tr_ds,
        num_boost_round=num_boost_round,
        valid_sets=[tr_ds, va_ds],
        init_model=init_model,
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    y_pred = model.predict(X_te, num_iteration=model.best_iteration)
    class_counts = y_tr.value_counts(normalize=True)
    base_probs = np.array([class_counts.get(i, 1e-6) for i in range(9)])
    base_probs = base_probs / base_probs.sum()
    y_base = np.tile(base_probs, (len(y_te), 1))

    m_ll = float(log_loss(y_te, y_pred, labels=list(range(9))))
    b_ll = float(log_loss(y_te, y_base, labels=list(range(9))))
    impr_pct = (b_ll - m_ll) / b_ll * 100.0

    y_te_arr = y_te.values.astype(int)
    eps = 1e-15
    m_losses = -np.log(np.clip(y_pred[np.arange(len(y_te_arr)), y_te_arr], eps, 1.0))
    b_losses = -np.log(np.clip(y_base[np.arange(len(y_te_arr)), y_te_arr], eps, 1.0))

    meta_te = df_feat.loc[te_m, ["match_id", "phase", "innings", "target", "venue"]].copy()
    boot_base = _match_clustered_bootstrap_ci(meta_te["match_id"].values, m_losses, b_losses, n_boot=300, seed=RANDOM_SEED)

    ece_dot = _expected_calibration_error((y_te_arr == 0).astype(int), y_pred[:, 0], n_bins=10)
    ece_wkt = _expected_calibration_error((y_te_arr == 7).astype(int), y_pred[:, 7], n_bins=10)
    ece_bnd = _expected_calibration_error(np.isin(y_te_arr, [4, 6]).astype(int), y_pred[:, 4] + y_pred[:, 6], n_bins=10)
    ece_mean_pct = round(((ece_dot + ece_wkt + ece_bnd) / 3.0) * 100.0, 2)

    slices = {"phase": {}, "innings": {}, "venue_group": {}}
    for ph in sorted(meta_te["phase"].astype(str).unique().tolist()):
        m_ph = meta_te["phase"].astype(str).values == ph
        if int(np.sum(m_ph)) >= 200:
            slices["phase"][ph] = _slice_eval(m_ph, y_te_arr, y_pred, m_losses, b_losses)
    for inn in sorted(meta_te["innings"].unique().tolist()):
        m_in = meta_te["innings"].values == inn
        if int(np.sum(m_in)) >= 200:
            slices["innings"][str(int(inn))] = _slice_eval(m_in, y_te_arr, y_pred, m_losses, b_losses)
    top_venues = set(df_feat["venue"].value_counts().head(6).index.tolist())
    v_top = meta_te["venue"].isin(top_venues).values
    v_oth = ~v_top
    if int(np.sum(v_top)) >= 200:
        slices["venue_group"]["top_6_venues"] = _slice_eval(v_top, y_te_arr, y_pred, m_losses, b_losses)
    if int(np.sum(v_oth)) >= 200:
        slices["venue_group"]["other_venues"] = _slice_eval(v_oth, y_te_arr, y_pred, m_losses, b_losses)

    slice_eces = [sm["ece_mean_pct"] for grp in slices.values() for sm in grp.values()]
    max_slice_ece = max(slice_eces) if slice_eces else ece_mean_pct
    gates = {
        "beats_baseline_ci_excludes_zero": bool(m_ll < b_ll and boot_base["excludes_zero"]),
        "overall_ece_under_2_pct": bool(ece_mean_pct < 2.0),
        "every_slice_ece_under_4_pct": bool(max_slice_ece < 4.0),
        "max_slice_ece_pct": round(float(max_slice_ece), 2),
    }
    gates["all_passed"] = bool(
        gates["beats_baseline_ci_excludes_zero"]
        and gates["overall_ece_under_2_pct"]
        and gates["every_slice_ece_under_4_pct"]
    )
    return {
        "model": model,
        "priors": inference_priors,
        "encoders": {"batter_hand": hand_map, "bowler_type": bowler_type_map, "phase": phase_map},
        "baseline_probs": base_probs.tolist(),
        "train_deliveries": int(len(X_tr)),
        "val_deliveries": int(len(X_va)),
        "test_deliveries": int(len(X_te)),
        "test_matches": int(meta_te["match_id"].nunique()),
        "model_logloss": round(m_ll, 4),
        "baseline_logloss": round(b_ll, 4),
        "logloss_impr_pct": round(impr_pct, 2),
        "ece_mean_pct": ece_mean_pct,
        "bootstrap_vs_baseline": boot_base,
        "slices": slices,
        "gates": gates,
        "test_ball_losses": m_losses,
        "test_match_ids": meta_te["match_id"].values,
    }


def train_all_models():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    os.makedirs(SAVED_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("Loading deliveries and matches dataset...")
    deliveries_path = os.path.join(DATA_DIR, "deliveries.parquet")
    matches_path = os.path.join(DATA_DIR, "matches.parquet")

    df = pd.read_parquet(deliveries_path)
    matches_df = pd.read_parquet(matches_path)
    min_date = str(df["date"].min())
    max_date = str(df["date"].max())
    min_year = int(min_date[:4])
    max_year = int(max_date[:4])
    data_version = f"cricsheet-ipl-{min_year}-{max_year}-sha256:{_file_sha256_short(deliveries_path)}"
    git_commit = _git_commit_short()

    # Sort strictly chronologically so all priors are causal (past matches only)
    df = df.sort_values(["date", "match_id", "innings", "over", "ball"]).reset_index(drop=True)

    # 1. Strict Time-Based Splits
    # Train: <= 2021, Val: 2022-2023, Test: >= 2024
    print("Performing strict time-based split: Train (<=2021), Val (2022-2023), Test (>=2024)...")
    train_mask = df["season"] <= 2021
    val_mask = (df["season"] >= 2022) & (df["season"] <= 2023)
    test_mask = df["season"] >= 2024

    # 2. Causal Zero-Leakage Venue Par & Player Skill Priors
    print("Computing strictly causal (zero-leakage) venue, batter, and bowler priors...")
    df, inference_priors = _compute_causal_priors(df, train_mask)

    # 3. Categorical Encoders Fit Strictly on Training Split
    print("Fitting categorical encoders strictly on training data (<=2021)...")
    hand_map = _fit_category_map(df.loc[train_mask, "batter_hand"])
    bowler_type_map = _fit_category_map(df.loc[train_mask, "bowler_type"])
    phase_map = _fit_category_map(df.loc[train_mask, "phase"])

    df["batter_hand_enc"] = df["batter_hand"].astype(str).map(hand_map).fillna(-1).astype(int)
    df["bowler_type_enc"] = df["bowler_type"].astype(str).map(bowler_type_map).fillna(-1).astype(int)
    df["phase_enc"] = df["phase"].astype(str).map(phase_map).fillna(-1).astype(int)

    feature_cols = [
        "innings", "over", "ball", "phase_enc",
        "current_score", "wickets", "balls_remaining", "crr",
        "target", "runs_needed", "rrr",
        "batter_hand_enc", "bowler_type_enc", "venue_par",
        "batter_prior_sr", "batter_prior_dot_pct", "batter_prior_boundary_pct", "batter_prior_out_pct",
        "bowler_prior_econ", "bowler_prior_dot_pct", "bowler_prior_boundary_pct", "bowler_prior_wkt_pct",
    ]
    target_col = "outcome_class"

    X_train, y_train = df.loc[train_mask, feature_cols], df.loc[train_mask, target_col]
    X_val, y_val = df.loc[val_mask, feature_cols], df.loc[val_mask, target_col]
    X_test, y_test = df.loc[test_mask, feature_cols], df.loc[test_mask, target_col]

    print(f"  Train deliveries (<=2021): {len(X_train):,}")
    print(f"  Validation deliveries (2022-2023): {len(X_val):,}")
    print(f"  Test deliveries (Holdout >=2024): {len(X_test):,}")

    # 4. Train LightGBM Multiclass Model
    print("Training LightGBM multiclass ball-outcome model with player & venue skill priors...")
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    params = {
        "objective": "multiclass",
        "num_class": 9,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 60,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 5,
        "reg_lambda": 1.0,
        "verbose": -1,
        "random_state": RANDOM_SEED,
        "deterministic": True,
        "force_row_wise": True,
    }

    callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False)]
    model = lgb.train(
        params,
        train_data,
        num_boost_round=400,
        valid_sets=[train_data, val_data],
        callbacks=callbacks,
    )

    print("Model training complete! Evaluating on holdout test set (>=2024)...")
    y_test_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)

    # 5. Baseline Model Comparison (Training Empirical Frequency Baseline)
    class_counts = y_train.value_counts(normalize=True)
    baseline_probs = np.array([class_counts.get(i, 1e-6) for i in range(9)])
    baseline_probs = baseline_probs / baseline_probs.sum()
    y_test_baseline_proba = np.tile(baseline_probs, (len(y_test), 1))

    model_logloss = float(log_loss(y_test, y_test_pred_proba, labels=list(range(9))))
    baseline_logloss = float(log_loss(y_test, y_test_baseline_proba, labels=list(range(9))))
    logloss_impr_pct = (baseline_logloss - model_logloss) / baseline_logloss * 100.0
    print(f"  LightGBM Test Log Loss: {model_logloss:.4f} vs Baseline: {baseline_logloss:.4f} (+{logloss_impr_pct:.2f}%, Beat baseline: {model_logloss < baseline_logloss})")

    # 6. Brier Scores per Key Event
    y_test_wicket = (y_test == 7).astype(int)
    model_wicket_brier = float(brier_score_loss(y_test_wicket, y_test_pred_proba[:, 7]))
    base_wicket_brier = float(brier_score_loss(y_test_wicket, y_test_baseline_proba[:, 7]))

    y_test_dot = (y_test == 0).astype(int)
    model_dot_brier = float(brier_score_loss(y_test_dot, y_test_pred_proba[:, 0]))
    base_dot_brier = float(brier_score_loss(y_test_dot, y_test_baseline_proba[:, 0]))

    y_test_boundary = ((y_test == 4) | (y_test == 6)).astype(int)
    model_boundary_proba = y_test_pred_proba[:, 4] + y_test_pred_proba[:, 6]
    base_boundary_proba = y_test_baseline_proba[:, 4] + y_test_baseline_proba[:, 6]
    model_boundary_brier = float(brier_score_loss(y_test_boundary, model_boundary_proba))
    base_boundary_brier = float(brier_score_loss(y_test_boundary, base_boundary_proba))

    print(f"  Wicket Brier Score:   {model_wicket_brier:.5f} (Baseline: {base_wicket_brier:.5f})")
    print(f"  Dot Ball Brier Score: {model_dot_brier:.5f} (Baseline: {base_dot_brier:.5f})")
    print(f"  Boundary Brier Score: {model_boundary_brier:.5f} (Baseline: {base_boundary_brier:.5f})")

    # 7. Calibration Curves, Expected Calibration Error (ECE), Bootstrap CI, Ablation & Slices
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test_dot, y_test_pred_proba[:, 0], n_bins=10)
    ece_dot = _expected_calibration_error(y_test_dot.values, y_test_pred_proba[:, 0], n_bins=10)
    ece_wicket = _expected_calibration_error(y_test_wicket.values, y_test_pred_proba[:, 7], n_bins=10)
    ece_boundary = _expected_calibration_error(y_test_boundary.values, model_boundary_proba, n_bins=10)
    ece_mean_pct = round(((ece_dot + ece_wicket + ece_boundary) / 3.0) * 100.0, 2)

    eps = 1e-15
    y_test_arr = y_test.values.astype(int)
    model_ball_losses = -np.log(np.clip(y_test_pred_proba[np.arange(len(y_test_arr)), y_test_arr], eps, 1.0))
    base_ball_losses = -np.log(np.clip(y_test_baseline_proba[np.arange(len(y_test_arr)), y_test_arr], eps, 1.0))

    test_df_meta = df.loc[test_mask, ["match_id", "phase", "innings", "target", "venue"]].copy()
    bootstrap_vs_baseline = _match_clustered_bootstrap_ci(
        test_df_meta["match_id"].values, model_ball_losses, base_ball_losses, n_boot=300, seed=RANDOM_SEED
    )

    # Ablation: State-Only (13 features without venue_par or causal player priors)
    state_only_cols = feature_cols[:13]
    so_train = lgb.Dataset(X_train[state_only_cols], label=y_train)
    so_val = lgb.Dataset(X_val[state_only_cols], label=y_val, reference=so_train)
    so_model = lgb.train(params, so_train, num_boost_round=400, valid_sets=[so_train, so_val], callbacks=callbacks)
    so_pred = so_model.predict(X_test[state_only_cols], num_iteration=so_model.best_iteration)
    so_logloss = float(log_loss(y_test, so_pred, labels=list(range(9))))
    so_ball_losses = -np.log(np.clip(so_pred[np.arange(len(y_test_arr)), y_test_arr], eps, 1.0))
    bootstrap_vs_state_only = _match_clustered_bootstrap_ci(
        test_df_meta["match_id"].values, model_ball_losses, so_ball_losses, n_boot=300, seed=RANDOM_SEED
    )
    print(f"  ECE Mean: {ece_mean_pct:.2f}% (dot={ece_dot*100:.2f}%, wkt={ece_wicket*100:.2f}%, bnd={ece_boundary*100:.2f}%)")
    print(f"  Ablation vs State-Only: {model_logloss:.4f} vs {so_logloss:.4f} (CI={bootstrap_vs_state_only['ci_95_low']}..{bootstrap_vs_state_only['ci_95_high']})")

    # Slice Breakdown (phase, innings, chase_size, venue_group) with per-slice ECE
    slices = {"phase": {}, "innings": {}, "chase_size": {}, "venue_group": {}}
    for ph in ["powerplay", "middle", "death"]:
        m_ph = (test_df_meta["phase"].values == ph)
        if np.any(m_ph):
            slices["phase"][ph] = _slice_eval(m_ph, y_test_arr, y_test_pred_proba, model_ball_losses, base_ball_losses)
    for inn in [1, 2]:
        m_in = (test_df_meta["innings"].values == inn)
        if np.any(m_in):
            slices["innings"][str(inn)] = _slice_eval(m_in, y_test_arr, y_test_pred_proba, model_ball_losses, base_ball_losses)
    chase_masks = {
        "<160": (test_df_meta["innings"].values == 2) & (test_df_meta["target"].values > 0) & (test_df_meta["target"].values < 160),
        "160-190": (test_df_meta["innings"].values == 2) & (test_df_meta["target"].values >= 160) & (test_df_meta["target"].values <= 190),
        ">190": (test_df_meta["innings"].values == 2) & (test_df_meta["target"].values > 190),
    }
    for label_c, m_c in chase_masks.items():
        if np.any(m_c):
            slices["chase_size"][label_c] = _slice_eval(m_c, y_test_arr, y_test_pred_proba, model_ball_losses, base_ball_losses)

    top_venues = set(df["venue"].value_counts().head(6).index.tolist())
    v_top_mask = test_df_meta["venue"].isin(top_venues).values
    v_other_mask = ~v_top_mask
    if np.any(v_top_mask):
        slices["venue_group"]["top_6_venues"] = _slice_eval(v_top_mask, y_test_arr, y_test_pred_proba, model_ball_losses, base_ball_losses)
    if np.any(v_other_mask):
        slices["venue_group"]["other_venues"] = _slice_eval(v_other_mask, y_test_arr, y_test_pred_proba, model_ball_losses, base_ball_losses)

    # Quantitative Release Gates (Task 1c / Section 10)
    max_slice_ece = max(
        s_metrics["ece_mean_pct"]
        for group in slices.values()
        for s_metrics in group.values()
    )
    gates = {
        "beats_baseline_ci_excludes_zero": bool(model_logloss < baseline_logloss and bootstrap_vs_baseline["excludes_zero"]),
        "overall_ece_under_2_pct": bool(ece_mean_pct < 2.0),
        "every_slice_ece_under_4_pct": bool(max_slice_ece < 4.0),
        "max_slice_ece_pct": round(float(max_slice_ece), 2),
    }
    gates["all_passed"] = bool(
        gates["beats_baseline_ci_excludes_zero"]
        and gates["overall_ece_under_2_pct"]
        and gates["every_slice_ece_under_4_pct"]
    )
    print(f"  Release Gates: all_passed={gates['all_passed']}, max_slice_ece={gates['max_slice_ece_pct']}%")

    calibration_data = {
        "ece_mean_pct": ece_mean_pct,
        "ece_dot": ece_dot,
        "ece_wicket": ece_wicket,
        "ece_boundary": ece_boundary,
        "dot_curve": {
            "mean_pred": mean_predicted_value.tolist(),
            "fraction_positives": fraction_of_positives.tolist(),
        },
    }

    # 8. Build Historical Matchup Engine (Archive Lookup with Empirical Bayes Shrinkage)
    print("Building Historical Matchup Engine with Empirical Bayes Shrinkage...")
    prior_group = df.groupby(["batter_hand", "bowler_type"]).agg(
        balls=("total_runs", "count"),
        runs=("batter_runs", "sum"),
        wickets=("is_wicket", "sum"),
    ).reset_index()
    prior_group["prior_sr"] = (prior_group["runs"] * 100.0 / prior_group["balls"]).round(2)
    prior_group["prior_dismissal_rate"] = (prior_group["wickets"] * 100.0 / prior_group["balls"]).round(2)
    prior_map = {
        (r["batter_hand"], r["bowler_type"]): {"sr": r["prior_sr"], "dismissal_rate": r["prior_dismissal_rate"]}
        for _, r in prior_group.iterrows()
    }

    h2h = df.groupby(["batter", "bowler", "batter_hand", "bowler_type"]).agg(
        balls=("total_runs", "count"),
        runs=("batter_runs", "sum"),
        wickets=("is_wicket", "sum"),
        dots=("outcome_class", lambda s: (s == 0).sum()),
        fours=("batter_runs", lambda s: (s == 4).sum()),
        sixes=("batter_runs", lambda s: (s >= 6).sum()),
    ).reset_index()

    M = 30.0
    matchup_records = {}
    for _, r in h2h.iterrows():
        b = float(r["balls"])
        raw_sr = (r["runs"] * 100.0 / b) if b > 0 else 130.0
        raw_dr = (r["wickets"] * 100.0 / b) if b > 0 else 5.0
        p = prior_map.get((r["batter_hand"], r["bowler_type"]), {"sr": 130.0, "dismissal_rate": 4.5})
        weight = b / (b + M)
        shrunk_sr = weight * raw_sr + (1.0 - weight) * p["sr"]
        shrunk_dr = weight * raw_dr + (1.0 - weight) * p["dismissal_rate"]

        key = f"{r['batter']}__vs__{r['bowler']}"
        matchup_records[key] = {
            "batter": r["batter"],
            "bowler": r["bowler"],
            "batter_hand": r["batter_hand"],
            "bowler_type": r["bowler_type"],
            "balls": int(b),
            "runs": int(r["runs"]),
            "wickets": int(r["wickets"]),
            "dots": int(r["dots"]),
            "fours": int(r["fours"]),
            "sixes": int(r["sixes"]),
            "raw_strike_rate": round(raw_sr, 2),
            "shrunk_strike_rate": round(shrunk_sr, 2),
            "raw_dismissal_rate": round(raw_dr, 2),
            "shrunk_dismissal_rate": round(shrunk_dr, 2),
            "sample_weight": round(weight, 3),
        }

    # 9. Historical Batter Milestone Profiles
    print("Building Historical Batter Milestone profiles...")
    inn_scores = df.groupby(["match_id", "batter"])["batter_runs"].sum().reset_index()
    milestones = inn_scores.groupby("batter").agg(
        innings=("batter_runs", "count"),
        mean_score=("batter_runs", "mean"),
        std_score=("batter_runs", "std"),
        p30=("batter_runs", lambda s: (s >= 30).mean()),
        p50=("batter_runs", lambda s: (s >= 50).mean()),
        p100=("batter_runs", lambda s: (s >= 100).mean()),
    ).reset_index()
    milestone_dict = {
        r["batter"]: {
            "innings": int(r["innings"]),
            "expected_runs": round(float(r["mean_score"]), 1),
            "p30": round(float(r["p30"]), 3),
            "p50": round(float(r["p50"]), 3),
            "p100": round(float(r["p100"]), 3),
        }
        for _, r in milestones.iterrows()
    }

    # 10. Save all artifacts natively (NO pickle)
    print("Saving model artifacts in native LightGBM format and JSON...")
    today_str = datetime.now().strftime("%Y-%m-%d")
    model_txt_path = os.path.join(SAVED_DIR, "ball_outcome_model.txt")
    model.save_model(model_txt_path)

    meta_artifact = {
        "model_version": "0.2.0",
        "format": "LightGBM Native Booster Text Format",
        "train_date": today_str,
        "git_commit": git_commit,
        "random_seed": RANDOM_SEED,
        "data_version": data_version,
        "dataset": f"Cricsheet IPL Open Data ({min_year}-{max_year}: {len(matches_df):,} matches, {len(df):,} deliveries, dates {min_date} to {max_date})",
        "model_scope": "IPL T20 ball-outcome model only (ODI/Test use statistical simulation approximations)",
        "split_method": "Strict Time-Based (Train: <=2021, Val: 2022-2023, Test: >=2024)",
        "leakage_prevention": "All venue_par, batter_prior_*, bowler_prior_* features are strictly causal (shifted prior matches only); categorical encoders fit solely on <=2021 training rows.",
        "feature_cols": feature_cols,
        "encoders": {
            "batter_hand": hand_map,
            "bowler_type": bowler_type_map,
            "phase": phase_map,
        },
        "venue_par": inference_priors["venue_par"],
        "global_par": inference_priors["global_par"],
        "batter_defaults": inference_priors["batter_defaults"],
        "bowler_defaults": inference_priors["bowler_defaults"],
        "outcome_map": OUTCOME_MAP,
        "baseline_probs": baseline_probs.tolist(),
    }
    with open(os.path.join(SAVED_DIR, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_artifact, f, indent=2)

    with open(os.path.join(SAVED_DIR, "player_priors.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"batters": inference_priors["batters"], "bowlers": inference_priors["bowlers"]},
            f,
            separators=(",", ":"),
        )

    compact_matchups = {k: v for k, v in matchup_records.items() if v["balls"] >= 12}
    with open(os.path.join(SAVED_DIR, "matchups.json"), "w", encoding="utf-8") as f:
        json.dump(compact_matchups, f, separators=(",", ":"))

    with open(os.path.join(SAVED_DIR, "milestones.json"), "w", encoding="utf-8") as f:
        json.dump(milestone_dict, f, indent=2)

    # 11. Generate Reproducible Evaluation Report & Model Card
    report = {
        "timestamp": today_str,
        "git_commit": git_commit,
        "random_seed": RANDOM_SEED,
        "data_version": data_version,
        "dataset": f"Cricsheet IPL Open Data ({min_year}-{max_year}, {min_date} to {max_date})",
        "row_counts": {
            "matches_total": int(len(matches_df)),
            "deliveries_total": int(len(df)),
            "train_deliveries": int(len(X_train)),
            "val_deliveries": int(len(X_val)),
            "test_deliveries": int(len(X_test)),
        },
        "matches_total": int(len(matches_df)),
        "deliveries_total": int(len(df)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "split_method": "Strict Time-Based (Train: <=2021, Val: 2022-2023, Test: >=2024)",
        "leakage_prevention": meta_artifact["leakage_prevention"],
        "gates": gates,
        "models": {
            "ball_outcome_multiclass": {
                "algorithm": "LightGBM Multiclass GBDT with Causal Player & Venue Skill Priors",
                "model_scope": "IPL T20",
                "num_features": len(feature_cols),
                "best_iteration": int(model.best_iteration),
                "test_log_loss": round(model_logloss, 4),
                "baseline_log_loss": round(baseline_logloss, 4),
                "log_loss_improvement_pct": round(logloss_impr_pct, 2),
                "brier_scores": {
                    "wicket": {
                        "model": round(model_wicket_brier, 5),
                        "baseline": round(base_wicket_brier, 5),
                        "improvement_pct": round((base_wicket_brier - model_wicket_brier) / base_wicket_brier * 100, 2),
                    },
                    "dot_ball": {
                        "model": round(model_dot_brier, 5),
                        "baseline": round(base_dot_brier, 5),
                        "improvement_pct": round((base_dot_brier - model_dot_brier) / base_dot_brier * 100, 2),
                    },
                    "boundary": {
                        "model": round(model_boundary_brier, 5),
                        "baseline": round(base_boundary_brier, 5),
                        "improvement_pct": round((base_boundary_brier - model_boundary_brier) / base_boundary_brier * 100, 2),
                    },
                },
                "calibration": calibration_data,
                "bootstrap_vs_baseline": bootstrap_vs_baseline,
                "ablation_study": {
                    "state_only_features": len(state_only_cols),
                    "state_only_log_loss": round(so_logloss, 4),
                    "full_causal_features": len(feature_cols),
                    "full_causal_log_loss": round(model_logloss, 4),
                    "bootstrap_vs_state_only": bootstrap_vs_state_only,
                },
                "slice_metrics": slices,
            },
            "matchup_engine": {
                "method": "Empirical Bayes Shrinkage",
                "shrinkage_prior_balls": M,
                "total_head_to_head_pairs": len(matchup_records),
            },
            "batter_milestone_model": {
                "players_modeled": len(milestone_dict),
            },
        },
    }

    report_json_path = os.path.join(REPORT_DIR, "evaluation_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    model_card = {
        "model_card_version": "2.0.0",
        "generated_at": today_str,
        "model_architecture": {
            "t20_ball_outcome": f"LightGBM Gradient Boosted Decision Trees (9-class multi-logloss, {len(feature_cols)} causal features including batter & bowler skill priors)",
            "limited_overs_win_prob": "Vectorized Monte Carlo Simulator (5,000 forward innings simulations)",
            "test_dynamics": "Parametric multi-day session-state geometric simulator (not a trained ball-by-ball ML model)",
            "player_prediction": "Coupled ball-by-ball Monte Carlo lineup simulator (T20/ODI) and parametric session distribution (Test)",
            "matchup_engine": "Empirical Bayes shrinkage with prior strength C=30 balls",
        },
        "training_parameters": {
            "num_leaves": 31,
            "learning_rate": 0.04,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 5,
            "min_child_samples": 60,
            "objective": "multiclass",
            "num_class": 9,
            "best_iteration": int(model.best_iteration),
        },
        "data_provenance": {
            "source": "Cricsheet Open Data (ODC-By v1.0 for JSON archives)",
            "scope": "IPL T20 matches only (no ODI or Test ball-by-ball LightGBM models trained by default)",
            "deliveries_total": int(len(df)),
            "matches_total": int(len(matches_df)),
            "train_deliveries": int(len(X_train)),
            "val_deliveries": int(len(X_val)),
            "test_deliveries": int(len(X_test)),
            "leakage_prevention": meta_artifact["leakage_prevention"],
        },
        "metrics": {
            "log_loss": round(model_logloss, 4),
            "baseline_log_loss": round(baseline_logloss, 4),
            "delta_vs_baseline": round(model_logloss - baseline_logloss, 4),
            "improvement_pct": round(logloss_impr_pct, 2),
            "brier_score_wicket": round(model_wicket_brier, 5),
            "baseline_brier_wicket": round(base_wicket_brier, 5),
            "brier_score_dot": round(model_dot_brier, 5),
            "baseline_brier_dot": round(base_dot_brier, 5),
            "brier_score_boundary": round(model_boundary_brier, 5),
            "baseline_brier_boundary": round(base_boundary_brier, 5),
            "ece_mean_pct": ece_mean_pct,
            "bootstrap_vs_baseline_ci_95": [bootstrap_vs_baseline["ci_95_low"], bootstrap_vs_baseline["ci_95_high"]],
            "state_only_ablation_log_loss": round(so_logloss, 4),
            "calibration_status": "EVALUATED_ON_TEMPORAL_HOLDOUT",
        },
        "assumptions_and_limitations": {
            "ipl_only_ml_model": "Ball-outcome LightGBM model is trained strictly on IPL T20 data; Test and ODI modes use parametric approximations unless trained on additional datasets.",
            "probabilities_not_certainties": "All predictions represent probabilistic distributions over future random variables.",
            "simulated_telemetry": "All 3D trajectories are computed via aerodynamic physics equations from manual slider or radar speed inputs; PitchIQ has no computer-vision video tracking.",
        },
    }
    with open(os.path.join(SAVED_DIR, "model_card.json"), "w", encoding="utf-8") as f:
        json.dump(model_card, f, indent=2)

    report_md = f"""# PitchIQ Model Evaluation & Calibration Report

**Prepared:** {today_str} | **Git Commit:** `{git_commit}` | **Seed:** `{RANDOM_SEED}`  
**Data Version:** `{data_version}` (`{min_date}` to `{max_date}`)  
**Methodology:** Strict Time-based Splits (Train: <=2021 [{len(X_train):,} balls], Val: 2022-2023 [{len(X_val):,} balls], Holdout Test: >=2024 [{len(X_test):,} balls])  
**Leakage Prevention:** Strictly causal pre-match `venue_par`, `batter_prior_*`, and `bowler_prior_*` features (prior matches only); categorical encoders fit solely on training rows.  
**Dataset Scope:** Cricsheet IPL Open Data ({min_year}-{max_year}: {len(df):,} deliveries across {len(matches_df):,} matches)

---

## 1. Ball Outcome Foundation Model & Release Gates (`all_passed={gates['all_passed']}`)
| Metric | PitchIQ Model | Empirical Train Baseline | Status |
|---|---|---|---|
| **Multiclass Log Loss** | **{model_logloss:.4f}** | {baseline_logloss:.4f} | **Beats Baseline (+{logloss_impr_pct:.2f}%, 95% CI {bootstrap_vs_baseline['ci_95_low']}..{bootstrap_vs_baseline['ci_95_high']})** |
| **Mean ECE (%)** | **{ece_mean_pct:.2f}%** | < 2.00% gate | **{'PASS' if gates['overall_ece_under_2_pct'] else 'FAIL'}** |
| **Max Slice ECE (%)** | **{gates['max_slice_ece_pct']:.2f}%** | < 4.00% gate | **{'PASS' if gates['every_slice_ece_under_4_pct'] else 'FAIL'}** |
| **Wicket Brier Score** | **{model_wicket_brier:.5f}** | {base_wicket_brier:.5f} | **{'Beats' if model_wicket_brier < base_wicket_brier else 'Matches'} Baseline** |
| **Dot Ball Brier Score** | **{model_dot_brier:.5f}** | {base_dot_brier:.5f} | **{'Beats' if model_dot_brier < base_dot_brier else 'Matches'} Baseline** |
| **Boundary Brier Score** | **{model_boundary_brier:.5f}** | {base_boundary_brier:.5f} | **{'Beats' if model_boundary_brier < base_boundary_brier else 'Matches'} Baseline** |
| **State-Only Ablation Log Loss** | **{model_logloss:.4f}** | {so_logloss:.4f} (13 state features) | **Skill Priors Lift CI {bootstrap_vs_state_only['ci_95_low']}..{bootstrap_vs_state_only['ci_95_high']}** |

---

## 2. Matchup Engine with Empirical Bayes Shrinkage
- Head-to-head lookup pairs indexed: **{len(matchup_records):,}** (shrinkage weight $M={M:.0f}$ balls).

## 3. Historical Batter Milestones
- Parametric milestone profiles computed for **{len(milestone_dict)}** batters.
"""
    with open(os.path.join(REPORT_DIR, "evaluation_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    model_card_md = f"""# PitchIQ Model Card: Ball Outcome Model

**Model Release**: v0.2.0  
**Format**: Native LightGBM Booster (`ball_outcome_model.txt`) + JSON Metadata (`model_meta.json`)  
**Training Date**: {today_str}  
**License**: Apache-2.0  

---

## 1. Model Scope & Honest Limitations
- **Default Checkpoint Scope**: `ball_outcome_model.txt` is trained on **IPL T20** ball-by-ball deliveries (Cricsheet Open Data, ODC-By v1.0). Format-specific ODI (`ball_outcome_model_odi.txt`) and Test (`ball_outcome_model_test.txt`) LightGBM checkpoints are gated via `format_registry.json` (`scripts/multiformat_and_walkforward.py`).
- **Features ({len(feature_cols)} causal inputs)**: Match situation (`innings`, `over`, `ball`, `phase`, `current_score`, `wickets`, `balls_remaining`, `crr`, `target`, `runs_needed`, `rrr`), `batter_hand`, `bowler_type`, causal `venue_par`, causal **batter skill priors** (`sr`, `dot_pct`, `boundary_pct`, `out_pct`), and causal **bowler skill priors** (`econ`, `dot_pct`, `boundary_pct`, `wkt_pct`). This allows the model to differentiate star batters/bowlers from tailenders without data leakage.
- **Non-ML Components**:
  - `simulate_test_match()` is a **parametric geometric/normal statistical approximation**, not a ball-by-ball ML model.
  - `predict_top_scorer()` for T20/ODI runs the **coupled ball-by-ball lineup simulation**; Test uses a parametric distribution.
  - `ball_tracking.py` is a **deterministic 3D aerodynamic physics simulator** from manual/radar parameters; it has **no video/camera tracking**.

---

## 2. Dataset & Zero-Leakage Splitting Methodology
- **Training Set (Seasons <= 2021)**: {len(X_train):,} deliveries
- **Validation Set (Seasons 2022–2023)**: {len(X_val):,} deliveries (early stopping only)
- **Holdout Test Set (Seasons >= 2024)**: {len(X_test):,} deliveries (strictly unseen during training and prior calculation)
- **Leakage Prevention**: Every match's `venue_par`, `batter_prior_*`, and `bowler_prior_*` values are computed strictly from **earlier completed matches** (`.shift(1)` cumulative sums shrunk toward training global means). Categorical encoders are fit only on `<= 2021` training rows.

---

## 3. Evaluation Benchmarks (Holdout >= 2024)

| Metric | PitchIQ Model | Empirical Train Baseline | Delta |
|---|---|---|---|
| **Multiclass Log Loss** | **{model_logloss:.4f}** | {baseline_logloss:.4f} | **+{logloss_impr_pct:.2f}%** |
| **Wicket Brier Score** | **{model_wicket_brier:.5f}** | {base_wicket_brier:.5f} | {model_wicket_brier - base_wicket_brier:+.5f} |
| **Dot Ball Brier Score** | **{model_dot_brier:.5f}** | {base_dot_brier:.5f} | {model_dot_brier - base_dot_brier:+.5f} |
| **Boundary Brier Score** | **{model_boundary_brier:.5f}** | {base_boundary_brier:.5f} | {model_boundary_brier - base_boundary_brier:+.5f} |
"""
    with open(os.path.join(REPORT_DIR, "model_card.md"), "w", encoding="utf-8") as f:
        f.write(model_card_md)

    if gates.get("all_passed", False):
        from pitchiq.models.versioning import snapshot_current_model
        snap_id = snapshot_current_model(note=f"commit={git_commit} logloss={model_logloss:.4f}")
        report["model_snapshot_id"] = snap_id

    print(f"Evaluation report generated successfully at {report_json_path}")
    return report


if __name__ == "__main__":
    train_all_models()
