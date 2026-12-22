"""
PitchIQ CLI Entry Point
Provides command-line interface for running the platform, building data, training models, and manual scoring.
"""

import sys
import os
import argparse
import webbrowser
import uvicorn

def cmd_run(args):
    """Starts the PitchIQ server."""
    host = args.host
    port = args.port
    url = f"http://{host}:{port}"

    print("=" * 68)
    print("  PitchIQ: Open-Source Professional Cricket Analytics Platform")
    print("=" * 68)
    print(f"  • Web Dashboard:    {url}")
    print(f"  • Live Manual Scorer: {url}#scorer")
    print(f"  • REST & WebSocket API: {url}/docs")
    print("=" * 68)

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    from pitchiq.api.server import app
    uvicorn.run(app, host=host, port=port, log_level="info")

def cmd_build_data(args):
    """Downloads Cricsheet open data and builds DuckDB and Parquet datasets."""
    print("Starting data ingestion and DuckDB build...")
    from pitchiq.data.pipeline import extract_cricsheet_data
    extract_cricsheet_data(max_matches=args.limit)
    print("Data build completed successfully!")

def cmd_train(args):
    """Trains calibrated LightGBM model and generates reproducible model card."""
    print("Starting professional model training suite...")
    from pitchiq.models.train_models import train_all_models
    report = train_all_models()
    print("Model training and model card generation complete!")
    return report


def cmd_reproduce(args):
    """End-to-end reproducibility: download/build Cricsheet DB, train, evaluate, and enforce gates."""
    print("Running end-to-end PitchIQ reproducibility pipeline...")
    from pitchiq.data.pipeline import download_cricsheet_data, extract_cricsheet_data
    from pitchiq.models.train_models import train_all_models

    download_cricsheet_data(format_key="ipl", force=getattr(args, "force_download", False))
    extract_cricsheet_data(incremental=not getattr(args, "rebuild", False))
    report = train_all_models()
    gates = report.get("gates", {})
    print(f"Reproducibility gates summary: {gates}")
    if not gates.get("all_passed", False):
        print("[FAILED] One or more quantitative release gates failed!")
        sys.exit(1)
    print("[PASSED] All reproducibility & calibration release gates passed.")

def cmd_score(args):
    """Launches server directly to the manual live scorer."""
    args.no_browser = False
    args.host = "127.0.0.1"
    args.port = 8000
    print("Opening PitchIQ Manual Live Scorer...")
    try:
        webbrowser.open("http://127.0.0.1:8000#scorer")
    except Exception:
        pass
    from pitchiq.api.server import app
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

def cmd_test(args):
    """Runs automated test suite."""
    import unittest
    os.environ.setdefault("PITCHIQ_RATE_LIMIT_PER_MIN", "1000")
    tests_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tests")
    print(f"Discovering and running tests in {tests_dir}...")
    loader = unittest.TestLoader()
    suite = loader.discover(tests_dir)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

def cmd_adapt(args):
    """Executes autonomous incremental daily adaptation pipeline."""
    print("Starting PitchIQ autonomous daily model adaptation pipeline...")
    from pitchiq.models.continuous_learner import continuous_learner
    res = continuous_learner.run_daily_adaptation()
    if res.get("success"):
        print(f"  [OK] Model successfully adapted in {res['elapsed_seconds']}s")
        print(f"  [OK] Deliveries Ingested: {res['deliveries_trained']:,}")
        print(f"  [OK] Booster Trees:       {res['trees_before']} -> {res['trees_after']}")
        print(f"  [OK] Multi-Log-Loss:      {res['log_loss']}")
        print(f"  [OK] Prediction Drift:    {res['drift_score']}")
        print(f"  [OK] Health Status:       {res['status']}")
    else:
        print(f"  [FAILED] Adaptation failed: {res.get('message')}")
        sys.exit(1)

def cmd_rollback(args):
    """Rolls back saved model artifacts to the previous immutable version snapshot."""
    from pitchiq.models.versioning import list_versions, rollback_model
    if getattr(args, "list_versions", False):
        print("Available model snapshots:", list_versions())
        return
    res = rollback_model(target_version=getattr(args, "version", None))
    if res.get("success"):
        print(f"[OK] Rolled back {res['previous_version']} -> {res['rolled_back_to']} (files: {res['restored_files']})")
    else:
        print(f"[FAILED] Rollback failed: {res.get('error')}")
        sys.exit(1)

def cmd_doctor(args):
    """Runs production readiness & environment health diagnostics."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    saved_dir = root / "pitchiq" / "models" / "saved"
    required_artifacts = [
        "ball_outcome_model.txt",
        "ball_outcome_model_odi.txt",
        "ball_outcome_model_test.txt",
        "test_wdl_model.txt",
        "winprob_calibrator.json",
        "analyst_post_model.json",
        "player_priors_multiformat.json",
    ]
    missing_artifacts = [f for f in required_artifacts if not (saved_dir / f).exists()]

    from pitchiq.data.database import has_historical_dataset
    duck_path = str(root / "pitchiq" / "data" / "pitchiq.duckdb")
    has_duckdb = has_historical_dataset(duck_path)

    from pitchiq.engine.persistence import runtime_store
    runtime_ok = runtime_store.db_path.exists()

    from pitchiq.engine.ai_copilot import ai_copilot
    ollama_ok = ai_copilot._check_ollama()

    env_mode = os.getenv("PITCHIQ_ENV", "development").lower()
    api_keys_set = bool(os.getenv("PITCHIQ_API_KEYS", "").strip())
    req_key = os.getenv("PITCHIQ_REQUIRE_API_KEY", "false").lower() in ("1", "true", "yes")
    allow_rss = os.getenv("ALLOW_PUBLIC_RSS_DISPLAY", "true").lower() in ("1", "true", "yes")
    commercial_keys = [k for k in ("CRICAPI_KEY", "SPORTMONKS_TOKEN", "RAPIDAPI_KEY", "ENTITY_SPORTS_TOKEN") if os.getenv(k, "").strip()]

    report = {
        "python": sys.version.split()[0],
        "env_mode": env_mode,
        "missing_model_artifacts": missing_artifacts,
        "historical_duckdb_ready": has_duckdb,
        "runtime_sqlite_ready": runtime_ok,
        "auth_enforced": bool(req_key or env_mode == "production" or api_keys_set),
        "api_keys_configured": api_keys_set,
        "commercial_live_providers": commercial_keys,
        "allow_public_rss_display": allow_rss,
        "ollama_available": ollama_ok,
    }
    print(json.dumps(report, indent=2))
    if missing_artifacts or (env_mode == "production" and not api_keys_set):
        print("[FAILED] Doctor check detected missing artifacts or unsafe production config (PITCHIQ_ENV=production without PITCHIQ_API_KEYS).")
        sys.exit(1)
    print("[OK] PitchIQ environment checks passed.")

def main():
    parser = argparse.ArgumentParser(
        prog="pitchiq",
        description="PitchIQ: Real-Time Open-Source Cricket Analytics Platform"
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0")

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # run command (default)
    run_parser = subparsers.add_parser("run", help="Start the PitchIQ web server and live engine")
    run_parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    run_parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    run_parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")

    # build-data command
    data_parser = subparsers.add_parser("build-data", help="Download Cricsheet open data and build DuckDB")
    data_parser.add_argument("--limit", type=int, default=None, help="Limit number of matches parsed (optional)")

    # train command
    train_parser = subparsers.add_parser("train", help="Train calibrated LightGBM model and update model card")

    # score command
    score_parser = subparsers.add_parser("score", help="Open the Manual Live Match Scorer interface")

    # test command
    test_parser = subparsers.add_parser("test", help="Run automated test suite")

    # adapt command
    adapt_parser = subparsers.add_parser("adapt", help="Run autonomous daily incremental model adaptation")

    # reproduce command
    rep_parser = subparsers.add_parser("reproduce", help="Download data, build DuckDB/Parquet, train, evaluate, and enforce release gates")
    rep_parser.add_argument("--force-download", action="store_true", help="Re-download Cricsheet archive even if present")
    rep_parser.add_argument("--rebuild", action="store_true", help="Force full re-parse of archive instead of incremental")

    # rollback command
    rb_parser = subparsers.add_parser("rollback", help="Roll back active model artifacts to a previous immutable snapshot")
    rb_parser.add_argument("--version", default=None, help="Target snapshot version ID (defaults to previous snapshot)")
    rb_parser.add_argument("--list", dest="list_versions", action="store_true", help="List available snapshots")

    # doctor command
    subparsers.add_parser("doctor", help="Inspect environment, models, auth, DB, and live feed readiness")

    args = parser.parse_args()

    if args.command is None or args.command == "run":
        if args.command is None:
            # Default to run options
            args.host = "127.0.0.1"
            args.port = 8000
            args.no_browser = False
        cmd_run(args)
    elif args.command == "build-data":
        cmd_build_data(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "score":
        cmd_score(args)
    elif args.command == "test":
        cmd_test(args)
    elif args.command == "adapt":
        cmd_adapt(args)
    elif args.command == "reproduce":
        cmd_reproduce(args)
    elif args.command == "rollback":
        cmd_rollback(args)
    elif args.command == "doctor":
        cmd_doctor(args)

if __name__ == "__main__":
    main()
