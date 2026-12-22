# PitchIQ: Open-Source Cricket Analytics Platform

Live match analysis, calibrated LightGBM delivery prediction models, coupled Monte Carlo simulation, deterministic 3D ball trajectory physics simulation, commentary parsing, and read-only DuckDB analytics on an Apache-2.0 stack.

[![PitchIQ CI](https://github.com/santhoshvellore7119-web/Analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/santhoshvellore7119-web/Analyst/actions)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)

---

## 1. Quickstart (Fresh Clone Setup)

> **Important:** Raw archives (`*.zip`), processed datasets (`*.parquet`), recorded live feeds (`pitchiq/data/recordings/*.jsonl`), and the analytical database (`*.duckdb`) are excluded via `.gitignore`. Build the local dataset or run `pitchiq reproduce` after cloning.

### Reproducible Build & Verification
```bash
git clone https://github.com/santhoshvellore7119-web/Analyst.git
cd Analyst
pip install -r requirements.txt
pip install -e .

# End-to-end reproduction: download Cricsheet IPL archive, build DuckDB/Parquet,
# train causal LightGBM model, evaluate gates, and exit non-zero on failure:
python -m pitchiq.cli reproduce --rebuild

# Run pre-flight environment & security diagnostics:
python -m pitchiq.cli doctor

# Run full unit/integration test suite:
python -m pitchiq.cli test
```
- Production / Commercial deployment checklist (BYOK vs SaaS, API auth, cookie sessions, signed webhooks, RSS syndication policy): [`docs/COMMERCIAL_DEPLOYMENT.md`](docs/COMMERCIAL_DEPLOYMENT.md)
- Security & dependency hardening audit (`HttpOnly`/CSRF sessions, `uv.lock`, `pip-audit`, `Bandit`, `Gitleaks`, `Trivy`): [`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md)

### Launch Server & Docker
```bash
python -m pitchiq.cli run
# or directly to Manual Live Match Scorer:
python -m pitchiq.cli score
```
- Web dashboard: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- Legal & Attribution notice: [http://127.0.0.1:8000/legal](http://127.0.0.1:8000/legal)
- Docker Compose configuration is provided in [`Dockerfile`](Dockerfile) and [`docker-compose.yml`](docker-compose.yml) (enforces `--workers 1` for process-local match state, explicit `PITCHIQ_TRUSTED_PROXIES`, and required strong `PITCHIQ_API_KEYS`).
- Reproducible dependency lockfile: [`uv.lock`](uv.lock) (verify with `uv lock --check`).

---

## 2. Pluggable Real-Time Data Architecture & Operating Modes

PitchIQ separates live external feeds, manual scoring, historical replay, and simulated demos into four explicit operating modes—no invented or random fixture is ever shown as live:

1. **REAL_LIVE (`LIVE`)**: Connects to external cricket APIs (`GET /api/live/discover`, `POST /api/live/connect`, `GET /api/live/status`):
   - **CricketData.org (`CRICDATA`)**: Live match discovery (`currentMatches`), scorecards (`match_scorecard`), and ball-by-ball (`match_bbb` when `bbbEnabled: true`; otherwise returns `[]` without fabricating balls). Requires `CRICAPI_KEY`.
   - **Sportmonks (`SPORTMONKS`)**: Fixture discovery (`livescores`), details/scorecards (`fixtures/{id}`), and ball-by-ball parsing (`include=balls,scoreboards`). Requires `SPORTMONKS_TOKEN`.
   - **RapidAPI Cricbuzz (`CRICBUZZ`)**: Live matches (`matches/v1/live`) and reverse-chronological commentary (`mcenter/v1/{id}/comm`), with `speed_kmh: null` (`UNAVAILABLE`) honestly preserved. Requires `RAPIDAPI_KEY`.
   - **Entity Sports (`ENTITY_SPORTS`)**: Live matches and ball-by-ball commentary (`matches/{id}/innings/{inn}/commentary`) parsed via `commentary_parser`. Requires `ENTITY_SPORTS_TOKEN`.
   - **Public Live Scores RSS (`PUBLIC_RSS` — Zero Keys, `RSS_SCORE_ONLY`)**: Available via `GET /api/live/public-rss` and the **Public Live RSS** button in Live Discovery Radar.
     - **Source**: ESPNcricinfo public syndication feed (`https://static.cricinfo.com/rss/livescores.xml`).
     - **Update Rate**: Upstream feed declares `<ttl>2</ttl>` (~2-minute refresh cadence); PitchIQ polls every `20s` when connected.
     - **Terms**: Subject to Cricinfo RSS copyright/syndication terms (`© Cricinfo`)—personal/analytical display with attribution only, not licensed for commercial redistribution.
     - **Scope**: **Scores only, not ball-by-ball** (provides match titles and aggregate score strings; no batter/bowler identities or delivery-by-delivery commentary).
   - **Unconfigured Behavior**: Without commercial keys in `.env`, `/api/live/discover` returns `status: "UNCONFIGURED"`.
   - **Staleness & Raw Recording**: `RECORD_LIVE_FEEDS=true` (on by default) logs raw payloads, per-match `fraction_balls_delivered`, `delay_p95_ms`, and `scorecard_mismatches` to `pitchiq/data/recordings/*.jsonl`. `GET /api/live/status` and the dashboard header poll freshness every 5s and display a warning banner whenever age exceeds 60s. See [`docs/LIVE_TESTING.md`](docs/LIVE_TESTING.md) and [`scripts/compare_providers.py`](scripts/compare_providers.py).
2. **MANUAL_LIVE (`MANUAL`)**: Interactive real-time scorer enforcing MCC Laws of Cricket (Laws 18, 21, 22).
3. **HISTORICAL_REPLAY (`REPLAY`)**: Deterministic replay of Cricsheet matches from DuckDB (`GET /api/replay/fixtures`).
4. **SIMULATED_DEMO (`SIMULATED`)**: Static demonstration fixtures segregated under `GET /api/demo/fixtures` with explicit `SIMULATED` badges.

---

## 3. Machine Learning, Simulator & Parser Benchmarks

All features are strictly causal (shifted cumulative sums prior to each match, shrunk via Empirical Bayes toward training means) and evaluated on temporal holdouts (never random row splits), with match-clustered bootstrap confidence intervals (`n_boot=300`):

### A. IPL Ball-Outcome LightGBM (`cricsheet-ipl-2008-2026`, 1,243 matches, 295,732 deliveries)
- **Split**: Train `<=2021` (`208,042` balls), Val `2022–2023` (`35,775`), Holdout Test `>=2024` (`51,915`, 219 matches), seed `42`.
- **Holdout Test Log Loss (`>=2024`)**: **`1.6345`** vs. train empirical baseline **`1.6889`** (`+3.22%`, 95% CI `-0.05774 .. -0.05145`), beating 13-feature state-only ablation (`1.6455`, CI `-0.01269 .. -0.00934`).
- **Holdout Brier Scores**: Wicket `0.04795` (vs `0.04823`), Dot `0.18600` (vs `0.19501`), Boundary `0.16092` (vs `0.16602`).
- **Calibration Gates**: Mean ECE **`1.48%`** (< 2% gate), Max Slice ECE **`2.45%`** (< 4% gate), `gates.all_passed = True`.
- **Expanding Walk-Forward IPL (`2022–2026`)**: All 5 held-out test seasons beat baseline and pass ECE gates (`1.5900` in 2022, `1.5987` in 2023, `1.6317` in 2024, `1.6254` in 2025, `1.6384` in 2026; ECE `0.67%–1.45%`). See [`reports/walk_forward_report.json`](reports/walk_forward_report.json).

### B. Multi-Format & T20I Transfer Models
- **Format-Specific Model Routing ([simulator.py](pitchiq/engine/simulator.py))**: `PitchIQSimulator` loads per-format LightGBM models listed in `pitchiq/models/saved/format_registry.json` (`T20`/`IPL` -> `ball_outcome_model.txt`, `ODI` -> `ball_outcome_model_odi.txt`, `TEST` -> `ball_outcome_model_test.txt`) and routes predictions by `state["format"]`. A format is only marked `ui_enabled: true` when its model artifact passes release gates and is actually loaded in memory.
- **T20I (`<=2021`) -> IPL (`>=2024`) Transfer Ablation**: Pooling Cricsheet T20I + IPL (`1.6314`, CI `-0.00403 .. -0.00222`) and Pretrain+Finetune (`1.6334`, CI `-0.00225 .. -0.00008`) both slightly improve over IPL-only (`1.6345`) on IPL holdout; default IPL artifact remains IPL-only until promoted intentionally.
- **Dedicated ODI LightGBM (`ball_outcome_model_odi.txt`)**: Trained on `1,198,079` balls (`<=2021`), validated on `245,689` (`2022–2023`), tested on `273,964` (`>=2024`) -> Log Loss **`1.3056`** vs `1.3544` (`+3.61%`), Mean ECE **`0.26%`**, Max Slice ECE **`0.43%`**, `ui_enabled=True`.
- **Dedicated Test LightGBM (`ball_outcome_model_test.txt`)**: Trained on `1,427,859` balls (`<=2021`), validated on `148,756` (`2022–2023`), tested on `211,573` (`>=2024`) -> Log Loss **`1.0718`** vs `1.0937` (`+2.01%`), Mean ECE **`0.46%`**, Max Slice ECE **`0.58%`**, `ui_enabled=True`.
- **Calibrated Test Win/Draw/Loss Model (`test_wdl_model.txt`, `pitchiq/models/train_test_wdl.py`)**: Trained on `723` Test matches (`<=2021`), temperature-calibrated (`T`) on `81` matches (`2022–2023`), evaluated across **`125` unseen Test matches (`>=2024`, `15,948` checkpoints)** -> Log Loss **`0.7117`** vs class baseline `0.9992` (95% match-clustered CI `-0.3703 .. -0.2313`), Multiclass ECE **`2.0%`**, Accuracy **`68.59%`**, `gates.all_passed = True`. Integrated directly into `simulator.simulate_test_match()`.
- **Multi-Format Causal Player Skill Priors (`player_priors_multiformat.json`)**: Empirical-Bayes-shrunk batting & bowling priors built per format (`IPL`, `T20` 1.63M balls, `ODI` 1.72M balls, `TEST` 1.79M balls) via `scripts/build_multiformat_priors.py` and routed dynamically by `state["format"]`.

### C. Coupled Innings Simulator Backtest & Win-Probability Calibrator
- **Win-Probability Calibrator (`winprob_calibrator.json`, `pitchiq/models/train_winprob_calibrator.py`)**: 5-fold match-grouped CV on `2021–2023` validation rollouts selects `Platt (C=0.5)` or `Beta (C=0.5)` per `(format, innings)` and evaluates out-of-sample on unseen `>=2024` matches (500x match-clustered bootstrap 95% CIs on Log Loss delta):
  - **IPL (`213` matches — full `>=2024` holdout)**: ECE improved sharply (**`5.63% -> 3.20%`**, passing `< 5%` ECE gate), **but IPL Log Loss improvement is NOT statistically proven** (`0.5669 -> 0.5628`, 95% CI `-0.0192 .. +0.0093` crosses zero) and Brier ticked slightly worse (`0.1924 -> 0.1930`). By contrast, T20I and ODI show statistically clear Log Loss improvements:
  - **T20I (`260` matches)**: Log Loss `0.5341 -> 0.5043` (CI **`-0.2089 .. -0.0016`**), Brier `0.1775 -> 0.1723`, ECE **`6.50% -> 2.31%`** (`pass=True`).
  - **ODI (`220` matches)**: Log Loss `0.5640 -> 0.5180` (CI **`-0.1113 .. -0.0194`**), Brier `0.1878 -> 0.1758`, ECE **`8.91% -> 2.37%`** (`pass=True`).
- **Calibrated 2022–2025 IPL Sim Backtest (`583` innings, `2,279` checkpoints, `reports/simulator_backtest.json`)**:
  - **Win Probability (calibrator active)**: Log Loss **`0.5811`** (improved from `0.5999` uncalibrated vs resource baseline `0.6519`), Brier **`0.20038`** (vs `0.20313` uncalibrated and `0.22999` baseline), Overall ECE **`3.07%`** (`over_0: 4.54%`, `over_5: 5.38%`, `over_10: 4.40%`, `over_15: 5.33%`; cut nearly in half from `5.95%`, though still above the `< 2.0%` Section 19 calibration target).
  - **Score Projection & Milestones**: 80% interval covers **`75.35%`** of 288 1st-innings matches (median MAE `29.3` runs). `50+` Brier `0.14871` (vs `0.15049`) and `100+` `0.01493` (vs `0.01500`) marginally beat baseline, while `30+` Brier `0.23826` trails baseline `0.23579`.
  - **Coupled Top Scorer (`predict_top_scorer()`)**: Top-1 accuracy **`25.69%`** (vs baseline `23.44%`, a narrow edge within sample noise over 583 innings) and Top-3 **`62.15%`** (vs `61.28%`).

### D. Rule-Based Commentary Parser & Analyst/Cricketer Posts NLP (`analyst_post_model.json`)
- **Commentary Parser (`210` labelled lines: 150 dev / 60 unseen holdout)**: Shot zone accuracy **`96.67%`**, shot type `100.0%`, pitch length `96.67%`, pitch line `100.0%`, fielder `100.0%`, dismissal `100.0%`. All parses carry the **`FROM_COMMENTARY`** badge.
- **Analyst & Cricketer Post NLP (`pitchiq/models/train_analyst_model.py`, `pitchiq/engine/analyst_posts.py`)**: Pure-JSON TF-IDF `(1,2)`-gram + Logistic Regression dual heads classifying live ESPNcricinfo/BBC Cricket RSS & user-submitted notes (**display-only UI tags; does not alter match predictions**). Trained on `180` examples and evaluated on two `60`-example holdouts (both project-authored rather than independent third-party social feeds):
  - **External-style social/ticker holdout (`60` examples, `tests/fixtures/analyst_posts_external_style.jsonl`)**: Topic Accuracy **`76.67%`** (`F1=0.7609`, fails 85% gate), Edge Accuracy **`81.67%`** (`F1=0.8226`). Quoted conservatively in the UI.
  - **In-style holdout (`60` examples)**: Topic Accuracy `96.67%` (`F1=0.9666`), Edge Accuracy `88.33%` (`F1=0.8844`). Because out-of-domain phrasing drops topic accuracy by 20 points, `all_passed` in `analyst_model_report.json` applies only to the in-style split and this component remains display-only.

### E. Unified Match Selector, Sub-500ms Accumulator & Previous-Ball Time-Travel
- **All-Format Match Discovery (`GET /api/live/all-sources`, `POST /api/live/select-match`)**: Separately reports **ball-by-ball live feeds** (`0` without commercial keys), **RSS score-only headlines** (aggregate score strings only, not ball-by-ball), and **unseen `>=2024` Cricsheet simulated replays** across built formats (`IPL`, `T20`, `ODI`, `TEST`).
- **Source-Isolated Time-Travel Timeline (`GET /api/live/timeline`, `GET /api/live/ball/{ball_seq}`)**: `MatchAccumulator` isolates timelines by active source mode (`REPLAY`, `MANUAL`, `LIVE`) so switching from replay to manual commentary never interleaves old replay balls. Stores full per-ball snapshots (`scripts/eval_live_pipeline_all_formats.py`: **4-format replay benchmark p50 `86.2ms`, p95 `258.2ms`** — measures local simulated replay processing, not commercial live feeds; `< 500ms` gate passed, exact time-travel verified).

### F. Grassroots Scoring Corrections & Evidence-Backed Coach Report (Zero-Key Academy MVP)
- **Complete Grassroots Scoring Workflow (`pitchiq/engine/adapters.py`, `pitchiq/engine/state_engine.py`, `pitchiq/engine/persistence.py`)**: One-tap scoring (`POST /api/scorer/submit`), undo last ball (`POST /api/scorer/undo`), edit any prior delivery with deterministic full-match MCC law replay (`PUT /api/scorer/ball/{ball_index}`), multi-innings chase transitions (`POST /api/scorer/innings/complete`), live batting/bowling scorecards (`GET /api/scorer/scorecard`), and durable SQLite WAL match storage (`GET /api/scorer/matches`, `POST /api/scorer/load/{match_id}`).
- **Evidence-Backed Post-Match & Scouting Coach Report (`pitchiq/engine/coach_report.py`)**: Generates structured phase efficiency, batter dismissal vulnerabilities (with `< 6` ball small-sample warnings), bowler discipline/concession zones, turning-point WPA swings, and cross-match academy progression trends strictly from recorded deliveries (`GET /api/coach/report`). Exportable as Markdown (`.md`), printable HTML/PDF view (`.html`), or JSON (`GET /api/coach/report/export`).

---

## 4. Feature Provenance & Honest Limitations (What Is NOT Verified / Claimed)

| Module / Feature | Provenance Badge | Reality & Limitations |
|---|---|---|
| **3D Ball Trajectory & LBW Solver** | `SIMULATED` | Deterministic aerodynamic ODE solver (`ball_tracking.py`) from manual or radar inputs. **PitchIQ has NO computer-vision or broadcast video ball tracking.** |
| **Live External Feeds** | `LIVE` | Verified against recorded JSON payloads/mock clients for CricketData, Sportmonks, and Cricbuzz. **Live network calls to external providers remain UNVERIFIED locally because API keys are absent from `.env`.** |
| **Commentary Parser** | `FROM_COMMENTARY` | Rule/regex parser verified on 210 internal labelled lines (`150` dev / `60` holdout), not against live broadcaster feeds. |
| **Docker Runtime Execution** | — | `Dockerfile` and `docker-compose.yml` added and reviewed; **not executed locally** because the `docker` binary is not installed in this environment. |
| **Field Optimization** | `SIMULATED` | Theoretical angular boundary-gap and MCC restriction checks (`field_optimizer.py`), not camera-tracked fielder coordinates. |

---

## 5. CLI & API Operations

```bash
pitchiq build-data   # Download Cricsheet IPL JSON archive and build DuckDB + Parquet
pitchiq train        # Train causal IPL LightGBM model and snapshot immutable version
pitchiq reproduce    # Full data + train + evaluation + release gates (exits non-zero on failure)
pitchiq rollback     # Roll back active saved model artifacts to previous snapshot
pitchiq score        # Open Manual Live Match Scorer
pitchiq test         # Run full unit/integration test suite
```

See [`reports/evaluation_report.md`](reports/evaluation_report.md), [`reports/multiformat_evaluation.md`](reports/multiformat_evaluation.md), [`reports/model_card.md`](reports/model_card.md), [`docs/DATA_LICENSE.md`](docs/DATA_LICENSE.md), [`docs/LIVE_TESTING.md`](docs/LIVE_TESTING.md), and [`docs/AUDIT.md`](docs/AUDIT.md).
