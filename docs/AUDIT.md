# PitchIQ (Analyst) — Verified System Audit & Reconciliation Status

**Updated:** 2026-12-01  
**Repository:** [Analyst (PitchIQ)](https://github.com/santhoshvellore7119-web/Analyst)  

> **Note:** Earlier drafts of `AUDIT.md` mixed open audit findings with verified checklists. All historical audit issues listed below have been resolved in code; remaining unverified items are enumerated explicitly in Section 3.

---

## 1. Resolution of Historical Audit Findings

| Audit Finding | Resolution Applied | Verification Artifact |
|---|---|---|
| Simulated live discovery & default replay presented as live | Replaced `live_discovery.py` simulation with real `adapter_registry` discovery returning `UNCONFIGURED` when keys are absent; demo fixtures isolated under `/api/demo/fixtures` (`SIMULATED`); `/api/live/status` exposes source, age, and `is_stale` warning banner (>60s). | `test_real_api_integration.py`, `test_adapters.py` |
| Incomplete `HttpPollAdapter` & `SportmonksAdapter` | Implemented canonical delivery normalization, SHA-256 deduplication, scorecard reconciliation, default-on JSONL raw recording (`RECORD_LIVE_FEEDS=true`), and per-match telemetry (`fraction_balls_delivered`, `delay_p95_ms`, `scorecard_mismatches`). | `test_real_api_integration.py`, `scripts/compare_providers.py` |
| Hawk-Eye wording / physics simulator framing | Relabeled 3D trajectory solver (`ball_tracking.py`) and UI/docs as `SIMULATED` aerodynamic physics with zero computer-vision video tracking. | `test_tracking.py`, `/legal` |
| ML future leakage & dataset label (`2007` vs `2008–2026`) | Fixed Cricsheet season mapping (`"2007/08"` -> `2008`), enforced shifted causal pre-match priors + training-only encoders (`<=2021`), pinned `RANDOM_SEED=42`, added `pitchiq reproduce` with match-clustered bootstrap CI & ECE gates. | `reports/evaluation_report.json`, `test_model_gates.py` |
| Commentary parser false positives & decoupled simulator | Fixed negative contexts (`third umpire`, `DRS`, `third ball`), created 210-line benchmark (`96.67%` holdout zone accuracy, `1.67%` wrong-zone error), upgraded simulator to coupled per-over LightGBM rollout + 2022–2025 backtest. | `scripts/eval_commentary.py`, `scripts/backtest_simulator.py` |
| Production deployment hardening | Restricted CORS (`ALLOWED_ORIGINS`), `/v1` API key + rate limiting, structured JSON access logs, SQL DDL/DML blocklist, `/legal`, immutable model snapshotting + `pitchiq rollback`, CI release gate enforcement, deterministic staging replay check. | `test_production_hardening.py`, `.github/workflows/ci.yml` |

---

## 2. Measured Verification Summary
- **ML Release Gates (`reports/evaluation_report.json`)**: IPL Test Log Loss `1.6345` vs baseline `1.6889` (`+3.22%`, CI `-0.05774 .. -0.05145`), Mean ECE `1.48%` (<2%), Max Slice ECE `2.45%` (<4%).
- **Walk-Forward IPL (`2022–2026`)**: 5/5 seasons pass all gates (`+3.09%` to `+3.46%` over baseline, Mean ECE `0.67%–1.45%`).
- **Multi-Format Holdout (`>=2024`)**: ODI Log Loss `1.3056` vs `1.3544` (`+3.61%`, ECE `0.26%`), Test Log Loss `1.0718` vs `1.0937` (`+2.01%`, ECE `0.46%`). Both pass gates.

---

## 3. Explicitly Unverified Items (Not Claimed)
1. **Live external provider network calls (`CRICAPI_KEY`, `SPORTMONKS_TOKEN`, `RAPIDAPI_KEY`)**: No API keys are configured in `.env`; live network polling (`test_07_live_network_optional`) skips cleanly.
2. **Cross-provider real-match telemetry comparison**: Tested on recorded JSONL fixtures; awaits capturing a real live match with `compare_providers.py`.
3. **Computer-vision video ball/field tracking**: Not present in this repository (`ball_tracking.py` & `field_optimizer.py` are `SIMULATED`).
4. **Docker container build/boot locally**: `docker` is not installed in this environment; verified config structurally only.
