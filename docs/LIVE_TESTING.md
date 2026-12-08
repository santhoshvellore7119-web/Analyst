# PitchIQ Live Feed Testing & Recording Guide

PitchIQ never invents live match data. Without a configured commercial API key, `GET /api/live/discover` returns `UNCONFIGURED` rather than fabricating fixtures or scores.

## 0. Zero-Key Public Live Scores RSS (`PUBLIC_RSS`)

If you do not have commercial API keys, PitchIQ supports reading public live score headlines via `GET /api/live/public-rss` (or the **Public Live RSS (Free Scores)** button in **Live Discovery Radar**):

- **Source**: ESPNcricinfo Public Live Scores RSS (`https://static.cricinfo.com/rss/livescores.xml`)
- **Update Rate**: Upstream feed advertises `<ttl>2</ttl>` (~2-minute refresh interval); PitchIQ polls at `poll_interval=20.0s` when connected
- **Terms & Attribution**: Copyright `(c) Cricinfo`; strictly for personal/analytical display with attribution per Cricinfo RSS feed terms (no commercial redistribution)
- **Scope**: **Scores only, not ball-by-ball** (`RSS_SCORE_ONLY`). It provides match titles and aggregate score strings—not individual delivery events, batter/bowler IDs, or commentary lines.

For continuous ball-by-ball commentary, configure one of the API providers below (or stream commentary text lines to `POST /api/live/ingest-commentary`).

## 1. Configure Provider Credentials

Create or edit `.env` in the repository root and add one or more commercial cricket API credentials:

```env
# CricketData.org / CricAPI
CRICAPI_KEY=your_cricketdata_api_key

# RapidAPI Cricbuzz
RAPIDAPI_KEY=your_rapidapi_key
RAPIDAPI_HOST=cricbuzz-cricket.p.rapidapi.com

# Sportmonks Cricket API v2.0
SPORTMONKS_TOKEN=your_sportmonks_api_token

# Raw stream recording (enabled by default; set false to disable)
RECORD_LIVE_FEEDS=true
```

> Do not commit `.env` or API tokens to version control. Recorded raw feeds (`pitchiq/data/recordings/*.jsonl`) are ignored by git.

## 2. Launch PitchIQ

```bash
python -m pitchiq.cli run
```

The server starts on `http://127.0.0.1:8000` (check `/health` for readiness).

## 3. Discover & Connect to a Live Match

- **UI**: Open **Live Discovery Radar** in the left dock (or click **Radar** in the Match Centre). Select a live fixture and click **Connect**.
- **API**:
  1. List active live matches across configured providers:
     ```bash
     curl http://127.0.0.1:8000/api/live/discover
     ```
  2. Connect to a discovered match (`cric_*`, `sm_*`, or `cricbuzz_*`):
     ```bash
     curl -X POST http://127.0.0.1:8000/api/live/connect \
       -H "Content-Type: application/json" \
       -d '{"match_id": "sm_12345", "provider_id": "SPORTMONKS"}'
     ```

## 4. Monitor Freshness & Staleness Warnings

- `GET /api/live/status` reports `source`, `operating_mode`, `provenance_badge`, `last_update_age_s`, `is_stale`, `stale_warning`, `service_tier`, and per-provider `match_telemetry` (`fraction_balls_delivered`, `delay_p95_ms`, `scorecard_mismatches`).
- The web header displays live feed age (`#feed-age-display`), and `#stale-warning-banner` appears automatically whenever no delivery arrives for more than `60s`.

## 5. Compare Recorded Providers Offline

With `RECORD_LIVE_FEEDS=true` (default), every live fetch appends JSONL records to `pitchiq/data/recordings/<PROVIDER>_<match_id>.jsonl`. After capturing a match across providers, run:

```bash
python scripts/compare_providers.py
```

This prints a side-by-side table of delivered ball count, `fraction_balls_delivered`, `delay_p95_ms`, and `scorecard_mismatches` per provider. You can also deterministically replay any `.jsonl` file through `RecordedFeedReplayAdapter` (`pitchiq/engine/recorder.py`).
