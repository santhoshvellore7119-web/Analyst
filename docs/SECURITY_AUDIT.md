# PitchIQ Security & Dependency Hardening Audit

This document records the hardening architecture, dependency lock workflow, CI security scanners, and reviewed exceptions implemented in PitchIQ.

---

## 1. Browser Authentication & Session Management
- **No Persistent Master Credentials in Browser Storage**: `pitchiq/web/static/index.html` never writes `pitchiq_api_key` or `pitchiq_llm_key` to `localStorage` or `sessionStorage`, and clears any legacy keys on boot.
- **Server-Managed Sessions (`auth_sessions` in SQLite WAL)**:
  - `POST /api/auth/login` validates the API key server-side and sets an `HttpOnly`, `SameSite=lax` (and `Secure` when `PITCHIQ_COOKIE_SECURE=true` or in production unless explicitly disabled) `pitchiq_session` cookie backed by a SHA-256 hashed session token in `pitchiq/engine/persistence.py`.
  - Session expiration is enforced via `PITCHIQ_SESSION_TTL_SECONDS` (default `28800`s / 8h).
  - `POST /api/auth/logout` revokes the current session; `POST /api/auth/revoke-all` revokes all active sessions.
- **CSRF Protection**: Cookie-authenticated state-changing requests (`POST`, `PUT`, `PATCH`, `DELETE`) must supply a matching `X-CSRF-Token` header returned by `/api/auth/login` or `/api/auth/session`; missing or mismatched tokens return **HTTP `403`**.
- **Programmatic API Access**: Headless/CLI clients continue to authenticate via `X-API-Key` or `Authorization: Bearer <key>`.

---

## 2. Production Secrets, Proxy Security & Single-Worker Constraint
- **Fail-Closed Startup (`validate_production_security_config`)**: When `PITCHIQ_ENV=production`, server startup raises `RuntimeError` if `PITCHIQ_REQUIRE_API_KEY=false`, if `PITCHIQ_API_KEYS` is empty, or if any key is `<16` characters or matches weak defaults (`change-this-demo-key`, `changeme`, `secret`, `password`, `demo`, `test`, `admin`, `pitchiq`).
- **Docker Compose**: `docker-compose.yml` never loads `.env.example` and requires `${PITCHIQ_API_KEYS:?...}` explicitly.
- **Trusted Proxy Headers**: `Dockerfile` runs Uvicorn with `--proxy-headers --forwarded-allow-ips "${PITCHIQ_TRUSTED_PROXIES:-127.0.0.1}"` (no wildcard `*`). Deployments behind a reverse proxy must set `PITCHIQ_TRUSTED_PROXIES` to the proxy's explicit IP or CIDR.
- **Single-Worker Enforcement**: `Dockerfile` passes `--workers 1` because live WebSocket rooms and `MatchAccumulator` state are process-local.

---

## 3. Dependency Hardening & `uv.lock`
- **`httpx2` Investigation & Removal**: Repository-wide search confirmed `httpx2` had zero Python imports across `pitchiq/`, `tests/`, and `scripts/`. It was removed from `pyproject.toml` and `requirements.txt`.
- **Reproducible Locking (`uv.lock`)**:
  - `uv.lock` is committed and verified in CI (`uv lock --check`) across Python `>=3.10` (`3.10`, `3.11`, `3.12`).
  - **Update Procedure**:
    ```bash
    uv lock --upgrade-package <package>
    uv lock --check
    pip-audit -r requirements.txt --ignore-vuln CVE-2026-92786
    ```

---

## 4. CI Security Scanning & Reviewed Exceptions
The `.github/workflows/ci.yml` `security` job runs on every push and pull request using pinned GitHub Actions:
- **`pip-audit`** (`pip-audit -r requirements.txt --ignore-vuln CVE-2026-92786`)
- **`Bandit`** (`bandit -r pitchiq -lll` and `bandit -r pitchiq -ll -s B310,B608`)
- **`Gitleaks`** (`gitleaks/gitleaks-action@v2.3.9`)
- **`Trivy` Container Scan** (`aquasecurity/trivy-action@v0.35.0` on built Docker image for `CRITICAL,HIGH`)

### Reviewed Exceptions
| Tool / ID | Target | Justification & Mitigation |
| :--- | :--- | :--- |
| `pip-audit` `CVE-2026-92786` | `lightgbm==4.7.0` | Latest released LightGBM version on PyPI; no upstream patched version exists yet. Model files are local trusted repository artifacts (`pitchiq/models/saved/`). Re-evaluate on next LightGBM release. |
| `Bandit` `B314` (Fixed) | `adapters.py`, `analyst_posts.py` | Replaced `xml.etree.ElementTree` with `defusedxml.ElementTree` (`defusedxml>=0.7.1`). Zero `B314` findings remain. |
| `Bandit` `B310` | `urllib.request.urlopen` calls | URLs are hardcoded provider endpoints or validated by `validate_webhook_url` (`https://` + SSRF private/loopback/link-local/metadata IP blocking). |
| `Bandit` `B608` | Parameterized/allowlisted SQL helpers | `nl_query.py` validates AST read-only `SELECT` allowlists and rejects comments/multi-statements; internal DuckDB/SQLite queries bind parameters via `?`. |
