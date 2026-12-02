"""
Builds per-format Empirical-Bayes-shrunk player skill priors across all 4 Cricsheet archives:
IPL, T20 (IPL + T20I), ODI, and TEST -> pitchiq/models/saved/player_priors_multiformat.json.
Uses strictly training-anchored baselines (<=2021) for shrinkage defaults.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "pitchiq" / "data" / "processed"
SAVED_DIR = REPO_ROOT / "pitchiq" / "models" / "saved"


def compute_format_player_priors(df: pd.DataFrame, m_prior: float = 30.0) -> Dict[str, Any]:
    """Computes shrunk batter and bowler priors from a format dataframe."""
    train_df = df[df["season"] <= 2021]
    if train_df.empty:
        train_df = df
    n_tr = max(1, len(train_df))
    bat_defaults = {
        "sr": round(float(train_df["batter_runs"].sum() * 100.0 / n_tr), 2),
        "dot_pct": round(float((train_df["outcome_class"] == 0).mean()), 4),
        "boundary_pct": round(float(train_df["outcome_class"].isin([4, 6]).mean()), 4),
        "out_pct": round(float(train_df["is_wicket"].mean()), 4),
    }
    bowl_defaults = {
        "econ": round(float(train_df["total_runs"].sum() * 6.0 / n_tr), 2),
        "dot_pct": round(float((train_df["outcome_class"] == 0).mean()), 4),
        "boundary_pct": round(float(train_df["outcome_class"].isin([4, 6]).mean()), 4),
        "wkt_pct": round(float(train_df["is_wicket"].mean()), 4),
    }

    work = df[["batter", "bowler", "batter_runs", "total_runs", "outcome_class", "is_wicket"]].copy()
    work["is_dot"] = (work["outcome_class"] == 0).astype(np.float32)
    work["is_bnd"] = work["outcome_class"].isin([4, 6]).astype(np.float32)
    work["balls"] = 1.0

    bat_agg = work.groupby("batter", as_index=False)[["balls", "batter_runs", "is_dot", "is_bnd", "is_wicket"]].sum()
    d_b = bat_agg["balls"].values + m_prior
    bat_sr = np.round((bat_agg["batter_runs"].values * 100.0 + bat_defaults["sr"] * m_prior) / d_b, 2)
    bat_dot = np.round((bat_agg["is_dot"].values + bat_defaults["dot_pct"] * m_prior) / d_b, 4)
    bat_bnd = np.round((bat_agg["is_bnd"].values + bat_defaults["boundary_pct"] * m_prior) / d_b, 4)
    bat_out = np.round((bat_agg["is_wicket"].values + bat_defaults["out_pct"] * m_prior) / d_b, 4)

    batters = {
        name: {
            "balls": int(b),
            "sr": float(sr),
            "dot_pct": float(dp),
            "boundary_pct": float(bp),
            "out_pct": float(op),
        }
        for name, b, sr, dp, bp, op in zip(bat_agg["batter"], bat_agg["balls"], bat_sr, bat_dot, bat_bnd, bat_out)
    }

    bowl_agg = work.groupby("bowler", as_index=False)[["balls", "total_runs", "is_dot", "is_bnd", "is_wicket"]].sum()
    d_w = bowl_agg["balls"].values + m_prior
    bowl_econ = np.round((bowl_agg["total_runs"].values * 6.0 + bowl_defaults["econ"] * m_prior) / d_w, 2)
    bowl_dot = np.round((bowl_agg["is_dot"].values + bowl_defaults["dot_pct"] * m_prior) / d_w, 4)
    bowl_bnd = np.round((bowl_agg["is_bnd"].values + bowl_defaults["boundary_pct"] * m_prior) / d_w, 4)
    bowl_wkt = np.round((bowl_agg["is_wicket"].values + bowl_defaults["wkt_pct"] * m_prior) / d_w, 4)

    bowlers = {
        name: {
            "balls": int(b),
            "econ": float(ec),
            "dot_pct": float(dp),
            "boundary_pct": float(bp),
            "wkt_pct": float(wp),
        }
        for name, b, ec, dp, bp, wp in zip(bowl_agg["bowler"], bowl_agg["balls"], bowl_econ, bowl_dot, bowl_bnd, bowl_wkt)
    }

    return {
        "matches": int(df["match_id"].nunique()),
        "deliveries": int(len(df)),
        "batter_defaults": bat_defaults,
        "bowler_defaults": bowl_defaults,
        "batters": batters,
        "bowlers": bowlers,
    }


def main() -> int:
    cols = ["match_id", "season", "batter", "bowler", "batter_runs", "total_runs", "outcome_class", "is_wicket"]
    df_ipl = pd.read_parquet(DATA_DIR / "deliveries.parquet", columns=cols)
    df_t20i = pd.read_parquet(DATA_DIR / "deliveries_t20.parquet", columns=cols)
    df_odi = pd.read_parquet(DATA_DIR / "deliveries_odi.parquet", columns=cols)
    df_test = pd.read_parquet(DATA_DIR / "deliveries_test.parquet", columns=cols)

    df_t20_all = pd.concat([df_ipl, df_t20i], ignore_index=True)

    payload = {
        "generated_at": datetime.now().isoformat(),
        "formats": {
            "IPL": compute_format_player_priors(df_ipl),
            "T20": compute_format_player_priors(df_t20_all),
            "ODI": compute_format_player_priors(df_odi),
            "TEST": compute_format_player_priors(df_test),
        },
    }

    out_path = SAVED_DIR / "player_priors_multiformat.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    for fk, fd in payload["formats"].items():
        print(
            f"[Priors {fk}] matches={fd['matches']:,} deliveries={fd['deliveries']:,} "
            f"batters={len(fd['batters']):,} bowlers={len(fd['bowlers']):,}"
        )
    print(f"Saved {out_path} ({os.path.getsize(out_path):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
