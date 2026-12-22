# PitchIQ Commercial & Self-Hosted Deployment Guide

This guide documents how to run **PitchIQ** as a hardened self-hosted product, commercial B2B/API service, or Bring-Your-Own-Key (BYOK) desktop studio cleanly and legally.

---

## 1. Software & Data Licensing Compliance

| Component | License / Terms | Permitted Product Usage |
| :--- | :--- | :--- |
| **PitchIQ Code & Trained Weights** | Apache-2.0 (`LICENSE`) | Commercial & private deployment, modification, API monetization allowed. |
| **Cricsheet Historical Archives** | ODC-By v1.0 (`docs/DATA_LICENSE.md`) | Commercial & analytical usage permitted **with attribution** (`GET /legal` & `GET /api/legal` serve attribution automatically). |
| **ESPNcricinfo Public Live RSS (`PUBLIC_RSS`)** | `© Cricinfo` Syndication Terms | **Personal / analytical display only.** Set `ALLOW_PUBLIC_RSS_DISPLAY=false` when operating as a commercial SaaS product. |
| **Commercial Live APIs (`CRICAPI_KEY`, `SPORTMONKS_TOKEN`, `ENTITY_SPORTS_TOKEN`, `RAPIDAPI_KEY`)** | Provider Commercial Plan | Supply your own licensed commercial credentials in `.env` (`CRICAPI_KEY`, etc.) matching your distribution tier. |

---

## 2. Production Security Checklist

Set these environment variables before exposing PitchIQ beyond `127.0.0.1`:

```env
PITCHIQ_ENV=production
PITCHIQ_REQUIRE_API_KEY=true
PITCHIQ_API_KEYS=<generate-strong-random-key-1-at-least-16-chars>,<key-2>
PITCHIQ_WEBHOOK_SECRET=<generate-hmac-sha256-secret>
PITCHIQ_TRUSTED_PROXIES=127.0.0.1
PITCHIQ_COOKIE_SECURE=true
PITCHIQ_SESSION_TTL_SECONDS=28800
PITCHIQ_RATE_LIMIT_PER_MIN=120
ALLOWED_ORIGINS=https://your-domain.com
ALLOW_PUBLIC_RSS_DISPLAY=false
```

### What This Enforces Automatically
- Startup validation (`validate_production_security_config`) **refuses to boot** in `PITCHIQ_ENV=production` if `PITCHIQ_API_KEYS` is missing, shorter than 16 characters, uses weak defaults (`change-this-demo-key`), or sets `PITCHIQ_REQUIRE_API_KEY=false`.
- All `/v1/*` routes and **all `/api/*` routes (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`, excluding public `/api/legal` and non-secret `/api/auth/session`, `/api/auth/login`)** reject unauthenticated requests with **HTTP `401`** unless a valid `X-API-Key` / `Authorization: Bearer` header or an active server-managed `HttpOnly` `pitchiq_session` cookie (with `X-CSRF-Token` on mutations) is presented. Master API keys are never persisted in browser `localStorage` or `sessionStorage`.
- Proxy headers (`X-Forwarded-For` / `X-Forwarded-Proto`) are only trusted from `PITCHIQ_TRUSTED_PROXIES` (default `127.0.0.1`; never `*`). See [`docs/SECURITY_AUDIT.md`](SECURITY_AUDIT.md) for the full security and CI scanning audit.
- `GET /metrics` exposes **non-sensitive aggregate counters only** (`latency_p50_ms`, `latency_p95_ms`, `latency_samples`, `active_websocket_connections`, `events_processed_total`) with zero secrets, keys, webhook URLs, or match/user payloads.
- Fixed-window per-client rate limiting returns **HTTP `429`** with `Retry-After: 60`.
- Registered webhooks (`POST /v1/webhooks`) enforce `https://` and block SSRF targets (localhost, `.local`/`.internal`/`metadata.google.internal`, private, loopback, link-local `169.254.0.0/16`, CGNAT, and reserved IPs) at registration and dispatch (`follow_redirects=False`). Live webhook dispatch pins the connection directly to the validated IP (preserving `Host` and TLS `sni_hostname`) to close DNS TOCTOU races, signs payloads with `X-PitchIQ-Signature: sha256=...`, and persists receipts to SQLite WAL (`pitchiq/data/pitchiq_runtime.db`).
- Run pre-flight verification before starting traffic:

```bash
python -m pitchiq.cli doctor
python -m pitchiq.cli test
```

---

## 3. Architecture & Durability Notes
- **Analytical Archives (`pitchiq.duckdb`)**: Read-only historical analytics (safe across concurrent HTTP requests). On a fresh clone without `pitchiq build-data`, `/api/research/*` returns structured `dataset_ready: false` payloads cleanly instead of crashing.
- **Runtime State (`pitchiq_runtime.db`, SQLite WAL)**: Persists registered webhooks, delivery receipts, and API audit logs across container/process restarts.
- **Single-Worker Live State**: Live WebSocket rooms & ball-by-ball `MatchAccumulator` state live inside the `uvicorn` FastAPI process (`--workers 1` in `Dockerfile`).
