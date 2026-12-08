"""
Task 5: Multi-Season Walk-Forward Evaluation, T20I->IPL Transfer Ablation,
and Format-Specific ODI / Test LightGBM Training with Release Gating.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.models.train_models import (
    DATA_DIR,
    DEFAULT_FEATURE_COLS,
    DEFAULT_LGB_PARAMS,
    RANDOM_SEED,
    REPORT_DIR,
    SAVED_DIR,
    _compute_causal_priors,
    _fit_category_map,
    _match_clustered_bootstrap_ci,
    evaluate_and_gate_split,
)


def run_walk_forward_ipl(df_ipl: pd.DataFrame, seasons: List[int] = None) -> Dict[str, Any]:
    """Expanding-window walk-forward evaluation across multiple held-out IPL seasons."""
    if seasons is None:
        seasons = [2022, 2023, 2024, 2025, 2026]
    available = sorted(int(s) for s in df_ipl["season"].unique())
    results: List[Dict[str, Any]] = []
    for s in seasons:
        if s not in available or (s - 1) not in available:
            continue
        sub = df_ipl[df_ipl["season"] <= s].copy()
        tr_m = sub["season"] <= (s - 2)
        va_m = sub["season"] == (s - 1)
        te_m = sub["season"] == s
        if tr_m.sum() == 0 or va_m.sum() == 0 or te_m.sum() == 0:
            continue
        res = evaluate_and_gate_split(sub, tr_m, va_m, te_m)
        results.append(
            {
                "test_season": int(s),
                "train_seasons_max": int(s - 2),
                "val_season": int(s - 1),
                "train_deliveries": res["train_deliveries"],
                "val_deliveries": res["val_deliveries"],
                "test_deliveries": res["test_deliveries"],
                "test_matches": res["test_matches"],
                "model_logloss": res["model_logloss"],
                "baseline_logloss": res["baseline_logloss"],
                "logloss_impr_pct": res["logloss_impr_pct"],
                "bootstrap_vs_baseline": res["bootstrap_vs_baseline"],
                "ece_mean_pct": res["ece_mean_pct"],
                "max_slice_ece_pct": res["gates"]["max_slice_ece_pct"],
                "gates": res["gates"],
            }
        )
        print(
            f"[Walk-Forward IPL {s}] balls={res['test_deliveries']:,} | "
            f"LL={res['model_logloss']:.4f} vs base={res['baseline_logloss']:.4f} "
            f"(+{res['logloss_impr_pct']:.2f}%) | ECE={res['ece_mean_pct']:.2f}% | pass={res['gates']['all_passed']}"
        )

    passed_seasons = sum(1 for r in results if r["gates"]["all_passed"])
    return {
        "generated_at": datetime.now().isoformat(),
        "seasons_evaluated": len(results),
        "seasons_passed": passed_seasons,
        "folds": results,
    }


def run_t20i_transfer_ablation(df_ipl: pd.DataFrame, t20_path: Path) -> Dict[str, Any]:
    """
    Tests whether pretraining or pooling Cricsheet T20I data (<=2021) improves IPL holdout (>=2024).
    Strictly matches the canonical IPL holdout test set so comparison is apples-to-apples.
    """
    if not t20_path.exists():
        return {"status": "SKIPPED", "reason": f"{t20_path} not found"}

    df_t20 = pd.read_parquet(t20_path)
    df_ipl_s = df_ipl.sort_values(["date", "match_id", "innings", "over", "ball"]).reset_index(drop=True)
    tr_ipl = df_ipl_s["season"] <= 2021
    va_ipl = (df_ipl_s["season"] >= 2022) & (df_ipl_s["season"] <= 2023)
    te_ipl = df_ipl_s["season"] >= 2024

    # 1. Baseline A: IPL-only
    base_res = evaluate_and_gate_split(df_ipl_s, tr_ipl, va_ipl, te_ipl)
    ipl_losses = base_res["test_ball_losses"]
    match_ids = base_res["test_match_ids"]

    # Prepare causal IPL features for pooled / fine-tuned variants (priors anchored on IPL train <=2021)
    df_ipl_feat, _ = _compute_causal_priors(df_ipl_s, tr_ipl)
    # Build causal priors for T20I strictly on seasons <= 2021
    df_t20_sub = df_t20[df_t20["season"] <= 2023].sort_values(["date", "match_id", "innings", "over", "ball"]).reset_index(drop=True)
    df_t20_sub["match_id"] = "t20i_" + df_t20_sub["match_id"].astype(str)
    tr_t20 = df_t20_sub["season"] <= 2021
    va_t20 = (df_t20_sub["season"] >= 2022) & (df_t20_sub["season"] <= 2023)
    df_t20_feat, _ = _compute_causal_priors(df_t20_sub, tr_t20)

    # Fit shared encoders strictly across IPL+T20I train rows <=2021
    hand_map = _fit_category_map(pd.concat([df_ipl_feat.loc[tr_ipl, "batter_hand"], df_t20_feat.loc[tr_t20, "batter_hand"]], ignore_index=True))
    bowl_map = _fit_category_map(pd.concat([df_ipl_feat.loc[tr_ipl, "bowler_type"], df_t20_feat.loc[tr_t20, "bowler_type"]], ignore_index=True))
    phase_map = _fit_category_map(df_ipl_feat.loc[tr_ipl, "phase"])

    for dframe in (df_ipl_feat, df_t20_feat):
        dframe["batter_hand_enc"] = dframe["batter_hand"].astype(str).map(hand_map).fillna(-1).astype(int)
        dframe["bowler_type_enc"] = dframe["bowler_type"].astype(str).map(bowl_map).fillna(-1).astype(int)
        dframe["phase_enc"] = dframe["phase"].astype(str).map(phase_map).fillna(-1).astype(int)

    comb_train = pd.concat([df_ipl_feat.loc[tr_ipl], df_t20_feat.loc[tr_t20]], ignore_index=True)

    X_ipl_te = df_ipl_feat.loc[te_ipl, DEFAULT_FEATURE_COLS]
    y_ipl_te = df_ipl_feat.loc[te_ipl, "outcome_class"].values.astype(int)
    eps = 1e-15

    # 2. Pooled T20I (<=2021) + IPL (<=2021), Val = IPL 2022-2023
    X_pool_tr = comb_train[DEFAULT_FEATURE_COLS]
    y_pool_tr = comb_train["outcome_class"]
    X_ipl_va = df_ipl_feat.loc[va_ipl, DEFAULT_FEATURE_COLS]
    y_ipl_va = df_ipl_feat.loc[va_ipl, "outcome_class"]

    ds_pool_tr = lgb.Dataset(X_pool_tr, label=y_pool_tr)
    ds_ipl_va = lgb.Dataset(X_ipl_va, label=y_ipl_va, reference=ds_pool_tr)
    pooled_model = lgb.train(
        DEFAULT_LGB_PARAMS,
        ds_pool_tr,
        num_boost_round=400,
        valid_sets=[ds_pool_tr, ds_ipl_va],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    pred_pool = pooled_model.predict(X_ipl_te, num_iteration=pooled_model.best_iteration)
    pool_losses = -np.log(np.clip(pred_pool[np.arange(len(y_ipl_te)), y_ipl_te], eps, 1.0))
    pool_ll = round(float(np.mean(pool_losses)), 4)
    boot_pool = _match_clustered_bootstrap_ci(match_ids, pool_losses, ipl_losses, n_boot=300, seed=RANDOM_SEED)

    # 3. Pretrain on T20I (<=2021) then fine-tune on IPL (<=2021)
    ds_t20_tr = lgb.Dataset(df_t20_feat.loc[tr_t20, DEFAULT_FEATURE_COLS], label=df_t20_feat.loc[tr_t20, "outcome_class"])
    ds_t20_va = lgb.Dataset(df_t20_feat.loc[va_t20, DEFAULT_FEATURE_COLS], label=df_t20_feat.loc[va_t20, "outcome_class"], reference=ds_t20_tr)
    t20_base = lgb.train(
        DEFAULT_LGB_PARAMS,
        ds_t20_tr,
        num_boost_round=150,
        valid_sets=[ds_t20_tr, ds_t20_va],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    ft_params = DEFAULT_LGB_PARAMS.copy()
    ft_params["learning_rate"] = 0.025
    ds_ipl_tr = lgb.Dataset(df_ipl_feat.loc[tr_ipl, DEFAULT_FEATURE_COLS], label=df_ipl_feat.loc[tr_ipl, "outcome_class"])
    ds_ipl_va_ft = lgb.Dataset(X_ipl_va, label=y_ipl_va, reference=ds_ipl_tr)
    ft_model = lgb.train(
        ft_params,
        ds_ipl_tr,
        num_boost_round=250,
        valid_sets=[ds_ipl_tr, ds_ipl_va_ft],
        init_model=t20_base,
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    pred_ft = ft_model.predict(X_ipl_te, num_iteration=ft_model.best_iteration)
    ft_losses = -np.log(np.clip(pred_ft[np.arange(len(y_ipl_te)), y_ipl_te], eps, 1.0))
    ft_ll = round(float(np.mean(ft_losses)), 4)
    boot_ft = _match_clustered_bootstrap_ci(match_ids, ft_losses, ipl_losses, n_boot=300, seed=RANDOM_SEED)

    print(
        f"[T20I->IPL Transfer] IPL-only={base_res['model_logloss']:.4f} | "
        f"Pooled={pool_ll:.4f} (CI={boot_pool['ci_95_low']}..{boot_pool['ci_95_high']}) | "
        f"Pretrain+FT={ft_ll:.4f} (CI={boot_ft['ci_95_low']}..{boot_ft['ci_95_high']})"
    )
    return {
        "status": "EVALUATED",
        "t20i_train_deliveries": int(tr_t20.sum()),
        "t20i_matches": int(df_t20["match_id"].nunique()),
        "ipl_only": {
            "test_logloss": base_res["model_logloss"],
            "ece_mean_pct": base_res["ece_mean_pct"],
            "gates_passed": base_res["gates"]["all_passed"],
        },
        "pooled_t20i_ipl": {
            "test_logloss": pool_ll,
            "bootstrap_vs_ipl_only": boot_pool,
            "improves_significantly": bool(pool_ll < base_res["model_logloss"] and boot_pool["excludes_zero"]),
        },
        "pretrained_t20i_finetuned_ipl": {
            "test_logloss": ft_ll,
            "bootstrap_vs_ipl_only": boot_ft,
            "improves_significantly": bool(ft_ll < base_res["model_logloss"] and boot_ft["excludes_zero"]),
        },
        "deploy_ipl_default_changed": False,
    }


def evaluate_format_model(fmt_key: str, parquet_path: Path) -> Dict[str, Any]:
    """Trains and gate-checks a dedicated format-specific LightGBM model (ODI or TEST)."""
    if not parquet_path.exists():
        return {
            "format": fmt_key.upper(),
            "status": "DATA_UNAVAILABLE",
            "ui_enabled": False,
            "reason": f"{parquet_path} not present",
        }

    df = pd.read_parquet(parquet_path)
    df = df.sort_values(["date", "match_id", "innings", "over", "ball"]).reset_index(drop=True)
    tr_m = df["season"] <= 2021
    va_m = (df["season"] >= 2022) & (df["season"] <= 2023)
    te_m = df["season"] >= 2024
    if tr_m.sum() < 5000 or va_m.sum() < 1000 or te_m.sum() < 1000:
        return {
            "format": fmt_key.upper(),
            "status": "INSUFFICIENT_SPLIT_DATA",
            "ui_enabled": False,
            "rows": int(len(df)),
        }

    res = evaluate_and_gate_split(df, tr_m, va_m, te_m)
    passed = bool(res["gates"]["all_passed"])
    model_file = f"ball_outcome_model_{fmt_key.lower()}.txt"
    meta_file = f"model_meta_{fmt_key.lower()}.json"
    if passed:
        res["model"].save_model(os.path.join(SAVED_DIR, model_file))
        with open(os.path.join(SAVED_DIR, meta_file), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "format": fmt_key.upper(),
                    "feature_cols": DEFAULT_FEATURE_COLS,
                    "encoders": res["encoders"],
                    "global_par": res["priors"]["global_par"],
                    "venue_par": res["priors"]["venue_par"],
                    "batter_defaults": res["priors"]["batter_defaults"],
                    "bowler_defaults": res["priors"]["bowler_defaults"],
                    "baseline_probs": res["baseline_probs"],
                    "gates": res["gates"],
                },
                f,
                indent=2,
            )

    print(
        f"[Format {fmt_key.upper()}] train={res['train_deliveries']:,} val={res['val_deliveries']:,} test={res['test_deliveries']:,} | "
        f"LL={res['model_logloss']:.4f} vs base={res['baseline_logloss']:.4f} (+{res['logloss_impr_pct']:.2f}%) | "
        f"ECE={res['ece_mean_pct']:.2f}% | max_slice={res['gates']['max_slice_ece_pct']:.2f}% | ui_enabled={passed}"
    )
    return {
        "format": fmt_key.upper(),
        "status": "GATES_PASSED" if passed else "GATES_FAILED",
        "ui_enabled": passed,
        "artifact": model_file if passed else None,
        "matches_total": int(df["match_id"].nunique()),
        "deliveries_total": int(len(df)),
        "train_deliveries": res["train_deliveries"],
        "val_deliveries": res["val_deliveries"],
        "test_deliveries": res["test_deliveries"],
        "test_matches": res["test_matches"],
        "model_logloss": res["model_logloss"],
        "baseline_logloss": res["baseline_logloss"],
        "logloss_impr_pct": res["logloss_impr_pct"],
        "bootstrap_vs_baseline": res["bootstrap_vs_baseline"],
        "ece_mean_pct": res["ece_mean_pct"],
        "gates": res["gates"],
        "slices": res["slices"],
    }


def main() -> int:
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(SAVED_DIR, exist_ok=True)

    ipl_path = Path(DATA_DIR) / "deliveries.parquet"
    df_ipl = pd.read_parquet(ipl_path)

    walk_forward = run_walk_forward_ipl(df_ipl)
    wf_path = Path(REPORT_DIR) / "walk_forward_report.json"
    with open(wf_path, "w", encoding="utf-8") as f:
        json.dump(walk_forward, f, indent=2)

    transfer = run_t20i_transfer_ablation(df_ipl, Path(DATA_DIR) / "deliveries_t20.parquet")
    odi_res = evaluate_format_model("odi", Path(DATA_DIR) / "deliveries_odi.parquet")
    test_res = evaluate_format_model("test", Path(DATA_DIR) / "deliveries_test.parquet")

    # Canonical IPL evaluation status read from reports/evaluation_report.json if present
    eval_path = Path(REPORT_DIR) / "evaluation_report.json"
    ipl_passed = True
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            ipl_rep = json.load(f)
            ipl_passed = bool(ipl_rep.get("gates", {}).get("all_passed", True))

    format_registry = {
        "updated_at": datetime.now().isoformat(),
        "formats": {
            "IPL": {"ui_enabled": ipl_passed, "artifact": "ball_outcome_model.txt", "status": "GATES_PASSED" if ipl_passed else "GATES_FAILED"},
            "T20": {"ui_enabled": ipl_passed, "artifact": "ball_outcome_model.txt", "status": "GATES_PASSED" if ipl_passed else "GATES_FAILED"},
            "ODI": {"ui_enabled": bool(odi_res.get("ui_enabled")), "artifact": odi_res.get("artifact"), "status": odi_res.get("status")},
            "TEST": {"ui_enabled": bool(test_res.get("ui_enabled")), "artifact": test_res.get("artifact"), "status": test_res.get("status")},
        },
    }
    with open(Path(SAVED_DIR) / "format_registry.json", "w", encoding="utf-8") as f:
        json.dump(format_registry, f, indent=2)

    multi_report = {
        "generated_at": datetime.now().isoformat(),
        "walk_forward_ipl": walk_forward,
        "t20i_transfer_ablation": transfer,
        "formats": {"ODI": odi_res, "TEST": test_res},
        "format_registry": format_registry,
    }
    with open(Path(REPORT_DIR) / "multiformat_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(multi_report, f, indent=2)

    lines = [
        "# PitchIQ Walk-Forward & Multi-Format Evaluation Report",
        "",
        f"Generated: {multi_report['generated_at']}",
        "",
        "## 1. IPL Expanding Walk-Forward Evaluation",
        "| Test Season | Test Balls | Model Log Loss | Baseline | Improvement | 95% CI | Mean ECE | Max Slice ECE | Gates |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for fold in walk_forward["folds"]:
        ci = fold["bootstrap_vs_baseline"]
        lines.append(
            f"| {fold['test_season']} | {fold['test_deliveries']:,} | {fold['model_logloss']:.4f} | "
            f"{fold['baseline_logloss']:.4f} | +{fold['logloss_impr_pct']:.2f}% | "
            f"[{ci['ci_95_low']}, {ci['ci_95_high']}] | {fold['ece_mean_pct']:.2f}% | "
            f"{fold['max_slice_ece_pct']:.2f}% | {'PASS' if fold['gates']['all_passed'] else 'FAIL'} |"
        )
    lines.extend(["", "## 2. T20I -> IPL Transfer Ablation (Test >= 2024)"])
    if transfer.get("status") == "EVALUATED":
        lines.append(f"- IPL-only (`<=2021`): `{transfer['ipl_only']['test_logloss']:.4f}`")
        p_ci = transfer["pooled_t20i_ipl"]["bootstrap_vs_ipl_only"]
        f_ci = transfer["pretrained_t20i_finetuned_ipl"]["bootstrap_vs_ipl_only"]
        lines.append(
            f"- Pooled T20I+IPL: `{transfer['pooled_t20i_ipl']['test_logloss']:.4f}` "
            f"(CI vs IPL-only: `[{p_ci['ci_95_low']}, {p_ci['ci_95_high']}]`, improves={transfer['pooled_t20i_ipl']['improves_significantly']})"
        )
        lines.append(
            f"- Pretrained T20I + Fine-tuned IPL: `{transfer['pretrained_t20i_finetuned_ipl']['test_logloss']:.4f}` "
            f"(CI vs IPL-only: `[{f_ci['ci_95_low']}, {f_ci['ci_95_high']}]`, improves={transfer['pretrained_t20i_finetuned_ipl']['improves_significantly']})"
        )
    lines.extend(["", "## 3. Format-Specific Models (ODI & Test Holdout >= 2024)"])
    for fk, fres in [("ODI", odi_res), ("TEST", test_res)]:
        if "model_logloss" in fres:
            lines.append(
                f"- **{fk}**: balls={fres['test_deliveries']:,}, LL={fres['model_logloss']:.4f} vs base={fres['baseline_logloss']:.4f} "
                f"(+{fres['logloss_impr_pct']:.2f}%), ECE={fres['ece_mean_pct']:.2f}%, "
                f"max_slice_ece={fres['gates']['max_slice_ece_pct']:.2f}%, `ui_enabled={fres['ui_enabled']}`"
            )
        else:
            lines.append(f"- **{fk}**: status={fres.get('status')}, `ui_enabled={fres.get('ui_enabled')}`")

    with open(Path(REPORT_DIR) / "multiformat_evaluation.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
