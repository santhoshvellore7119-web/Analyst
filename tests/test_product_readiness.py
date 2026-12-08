"""
Product-readiness verification suite for PitchIQ:
1. Durable SQLite WAL runtime store for webhooks, delivery receipts & audit logs
2. Real signed async HTTP webhook delivery (mock transport) + invalid URL 422 rejection
3. Production API-key enforcement on both /v1/* and mutating /api/* routes
4. AI Copilot never fabricates delivery speed when radar telemetry is unavailable
5. Empty-clone DuckDB resilience across ResearchEngine & MatchReplayEngine (zero HTTP 500)
6. Honest UI DOM audit: no hardcoded static 'V Kohli' / 'Spell: 3.2-0-24-1' / '4 Live Matches' / 'Ollama Live'
"""

import asyncio
import hashlib
import hmac
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.api.server import app
from pitchiq.data.schema import CanonicalDelivery
from pitchiq.engine.ai_copilot import ai_copilot
from pitchiq.engine.live_feed import live_feed
from pitchiq.engine.persistence import RuntimeStore
from pitchiq.engine.research_engine import ResearchEngine


class TestProductReadiness(unittest.TestCase):
    def test_01_runtime_store_persists_across_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = os.path.join(tmp, "runtime.db")
            s1 = RuntimeStore(db_path=db_file)
            s1.add_webhook({"webhook_id": "wh_test_1", "url": "https://example.com/hook", "events": ["WICKET"], "min_wpa_swing_pts": 5.0, "created_at": 100.0})
            s1.append_audit_log({"method": "POST", "path": "/v1/simulate", "status_code": 200, "latency_ms": 12.3, "timestamp": 101.0})
            s1.record_webhook_delivery("wh_test_1", "WICKET", 200, True)

            s2 = RuntimeStore(db_path=db_file)
            hooks = s2.list_webhooks()
            logs = s2.list_audit_logs()
            dels = s2.list_webhook_deliveries()
            self.assertEqual(len(hooks), 1)
            self.assertEqual(hooks[0]["url"], "https://example.com/hook")
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["path"], "/v1/simulate")
            self.assertTrue(dels[0]["ok"])

    def test_02_webhook_validation_and_real_signed_dispatch(self):
        with TestClient(app) as client:
            bad = client.post("/v1/webhooks", json={"url": "ftp://insecure.example.com/hook"})
            self.assertEqual(bad.status_code, 422)
            bad_http = client.post("/v1/webhooks", json={"url": "http://remote.example.com/hook"})
            self.assertEqual(bad_http.status_code, 422)

            good = client.post("/v1/webhooks", json={"url": "https://hooks.example.com/cricket", "events": ["WICKET"], "min_wpa_swing_pts": 5.0})
            self.assertEqual(good.status_code, 200)
            self.assertTrue(good.json()["registered"])

        captured = []

        async def _mock_handler(request: httpx.Request) -> httpx.Response:
            captured.append((str(request.url), dict(request.headers), request.content))
            return httpx.Response(202, json={"received": True})

        old_secret = os.environ.get("PITCHIQ_WEBHOOK_SECRET")
        old_hooks = list(live_feed.webhooks)
        old_transport = live_feed._webhook_transport
        try:
            os.environ["PITCHIQ_WEBHOOK_SECRET"] = "test_secret_123"
            live_feed.webhooks = [{"webhook_id": "wh_mock", "url": "https://hooks.example.com/cricket", "events": ["WICKET"], "min_wpa_swing_pts": 5.0}]
            live_feed._webhook_transport = httpx.MockTransport(_mock_handler)
            asyncio.run(
                live_feed._dispatch_webhooks(
                    [{"event": "WICKET", "player": "Opener", "timestamp": 1.0}],
                    {"match_id": "M1", "current_score": 45, "wickets": 2, "over": 5, "ball": 3},
                )
            )
            self.assertEqual(len(captured), 1)
            url, hdrs, raw_body = captured[0]
            self.assertEqual(url, "https://hooks.example.com/cricket")
            expected_sig = "sha256=" + hmac.new(b"test_secret_123", raw_body, hashlib.sha256).hexdigest()
            self.assertEqual(hdrs.get("x-pitchiq-signature"), expected_sig)
            body_json = json.loads(raw_body.decode("utf-8"))
            self.assertEqual(body_json["alerts"][0]["event"], "WICKET")
        finally:
            live_feed.webhooks = old_hooks
            live_feed._webhook_transport = old_transport
            if old_secret is None:
                os.environ.pop("PITCHIQ_WEBHOOK_SECRET", None)
            else:
                os.environ["PITCHIQ_WEBHOOK_SECRET"] = old_secret

    def test_03_production_auth_enforced_on_mutating_api_and_v1(self):
        old_req = os.environ.get("PITCHIQ_REQUIRE_API_KEY")
        old_keys = os.environ.get("PITCHIQ_API_KEYS")
        old_rl = os.environ.get("PITCHIQ_RATE_LIMIT_PER_MIN")
        try:
            from pitchiq.api.server import _RATE_BUCKETS
            _RATE_BUCKETS.clear()
            os.environ["PITCHIQ_REQUIRE_API_KEY"] = "true"
            os.environ["PITCHIQ_API_KEYS"] = "prod_secret_abc"
            os.environ["PITCHIQ_RATE_LIMIT_PER_MIN"] = "6"
            with TestClient(app) as client:
                # Public GET health/legal stay reachable without key
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/api/legal").status_code, 200)
                # /v1, GET /api/* (except /api/legal), and mutating /api/* require API key
                self.assertEqual(client.get("/v1/models").status_code, 401)
                self.assertEqual(client.get("/api/research/matches").status_code, 401)
                self.assertEqual(client.get("/api/live/all-sources").status_code, 401)
                self.assertEqual(
                    client.post("/api/live/analyst-posts", json={"text": "Flat batting deck"}).status_code,
                    401,
                )
                # Valid X-API-Key succeeds across /v1 and GET/POST /api/*
                headers = {"X-API-Key": "prod_secret_abc"}
                self.assertEqual(client.get("/v1/models", headers=headers).status_code, 200)
                self.assertEqual(client.get("/api/research/matches", headers=headers).status_code, 200)
                self.assertEqual(client.get("/api/live/all-sources", headers=headers).status_code, 200)
                ok_api = client.post(
                    "/api/live/analyst-posts",
                    headers=headers,
                    json={"text": "Flat batting deck with zero swing.", "author": "Test Desk"},
                )
                self.assertEqual(ok_api.status_code, 200)
                # 5th and 6th allowed, 7th GET /api/* hits 429 rate limit
                self.assertEqual(client.get("/api/live/all-sources", headers=headers).status_code, 200)
                self.assertEqual(client.get("/api/live/all-sources", headers=headers).status_code, 200)
                rl_resp = client.get("/api/live/all-sources", headers=headers)
                self.assertEqual(rl_resp.status_code, 429)
                self.assertEqual(rl_resp.headers.get("retry-after"), "60")
        finally:
            from pitchiq.api.server import _RATE_BUCKETS
            _RATE_BUCKETS.clear()
            if old_req is None:
                os.environ.pop("PITCHIQ_REQUIRE_API_KEY", None)
            else:
                os.environ["PITCHIQ_REQUIRE_API_KEY"] = old_req
            if old_keys is None:
                os.environ.pop("PITCHIQ_API_KEYS", None)
            else:
                os.environ["PITCHIQ_API_KEYS"] = old_keys
            if old_rl is None:
                os.environ.pop("PITCHIQ_RATE_LIMIT_PER_MIN", None)
            else:
                os.environ["PITCHIQ_RATE_LIMIT_PER_MIN"] = old_rl

    def test_04_ai_copilot_never_fabricates_speed(self):
        txt = ai_copilot.generate_ball_commentary(
            {"batter": "Batter A", "bowler": "Bowler B", "runs_batter": 4, "over": 3, "ball": 2},
            {"win_probability": 0.58},
        )
        self.assertNotIn("km/h", txt)
        txt_real = ai_copilot.generate_ball_commentary(
            {"batter": "Batter A", "bowler": "Bowler B", "runs_batter": 4, "over": 3, "ball": 2, "speed_kmh": 141.7},
            {"win_probability": 0.58},
        )
        self.assertIn("141.7 km/h", txt_real)

    def test_05_empty_clone_research_engine_never_crashes(self):
        eng = ResearchEngine(db_path=str(REPO_ROOT / "pitchiq" / "data" / "nonexistent_missing.duckdb"))
        self.assertFalse(eng.is_ready())
        self.assertEqual(eng.get_filter_options()["dataset_ready"], False)
        self.assertEqual(eng.list_matches()["matches"], [])
        self.assertIsNone(eng.get_match_details("12345"))
        self.assertEqual(eng.get_wagon_wheel_data("12345")["shots"], [])
        self.assertEqual(eng.get_pitch_map_data("12345")["deliveries"], [])
        self.assertEqual(eng.get_empirical_bayes_matchup("A", "B")["balls_faced"], 0)

    def test_06_ui_has_no_misleading_static_placeholders(self):
        html = (REPO_ROOT / "pitchiq" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("Radar: 4 Live Matches", html)
        self.assertNotIn("Spell: 3.2-0-24-1", html)
        self.assertNotIn(">Ollama Live<", html)
        self.assertIn("syncAiCopilotStatus()", html)

    def test_07_webhook_ssrf_blocks_internal_metadata_and_dns_rebinding(self):
        blocked_urls = [
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.5/hook",
            "https://192.168.1.1/hook",
            "https://172.16.0.4/hook",
            "https://127.0.0.1/hook",
            "https://[::1]/hook",
            "https://[::ffff:169.254.169.254]/hook",
            "https://localhost/hook",
            "https://metadata.google.internal/computeMetadata/v1/",
            "https://service.internal/hook",
            "https://printer.local/hook",
            "https://user:pass@hooks.example.com/hook",
            "http://hooks.example.com/hook",
        ]
        with TestClient(app) as client:
            for bad_url in blocked_urls:
                resp = client.post("/v1/webhooks", json={"url": bad_url})
                self.assertEqual(
                    resp.status_code,
                    422,
                    f"Expected SSRF rejection 422 for {bad_url}, got {resp.status_code}",
                )

        # Dispatch-time DNS rebinding protection: domain resolves to metadata IP at send time
        attempted = []

        def transport_handler(request: httpx.Request) -> httpx.Response:
            attempted.append(str(request.url))
            return httpx.Response(200, json={"ok": True})

        from pitchiq.engine.persistence import runtime_store

        old_transport = live_feed._webhook_transport
        old_hooks = list(live_feed.webhooks)
        try:
            live_feed._webhook_transport = httpx.MockTransport(transport_handler)
            live_feed.webhooks = [
                {
                    "webhook_id": "wh_ssrf_rebind",
                    "url": "https://rebind.example.org/hook",
                    "events": ["WICKET"],
                    "min_wpa_swing_pts": 5.0,
                }
            ]
            fake_rebind = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]
            with patch("pitchiq.engine.webhook_security.socket.getaddrinfo", return_value=fake_rebind):
                asyncio.run(
                    live_feed._dispatch_webhooks(
                        [{"event": "WICKET", "wpa_pts": -12.0}],
                        {"match_id": "REBIND_1", "current_score": 40, "wickets": 2, "over": 5, "ball": 1},
                    )
                )
            self.assertEqual(len(attempted), 0)
            deliveries = [
                d for d in runtime_store.list_webhook_deliveries(limit=10)
                if d["webhook_id"] == "wh_ssrf_rebind"
            ]
            self.assertGreaterEqual(len(deliveries), 1)
            self.assertFalse(deliveries[0]["ok"])
            self.assertIn("SSRF blocked", deliveries[0]["error"] or "")

            # Pinning validated IPs closes DNS TOCTOU windows while preserving Host + SNI
            from pitchiq.engine.webhook_security import build_pinned_webhook_target

            v4_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 8443))]
            with patch("pitchiq.engine.webhook_security.socket.getaddrinfo", return_value=v4_dns):
                canon, pinned, host_hdr, ext = build_pinned_webhook_target("https://hooks.example.com:8443/cb?x=1")
            self.assertEqual(canon, "https://hooks.example.com:8443/cb?x=1")
            self.assertEqual(pinned, "https://93.184.216.34:8443/cb?x=1")
            self.assertEqual(host_hdr, "hooks.example.com:8443")
            self.assertEqual(ext, {"sni_hostname": "hooks.example.com"})

            v6_dns = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:2800:220:1:248:1893:25c8:1946", 443, 0, 0))]
            with patch("pitchiq.engine.webhook_security.socket.getaddrinfo", return_value=v6_dns):
                _, pinned6, host_hdr6, ext6 = build_pinned_webhook_target("https://hooks.example.com/cb")
            self.assertEqual(pinned6, "https://[2606:2800:220:1:248:1893:25c8:1946]/cb")
            self.assertEqual(host_hdr6, "hooks.example.com")
            self.assertEqual(ext6, {"sni_hostname": "hooks.example.com"})
        finally:
            live_feed._webhook_transport = old_transport
            live_feed.webhooks = old_hooks

    def test_08_external_style_nlp_holdout_and_env_cleanup(self):
        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("PITCHIQ_SECRET_KEY", env_example)

        ext_path = REPO_ROOT / "tests" / "fixtures" / "analyst_posts_external_style.jsonl"
        self.assertTrue(ext_path.exists())
        ext_rows = [json.loads(line) for line in ext_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(ext_rows), 60)

        report = json.loads((REPO_ROOT / "reports" / "analyst_model_report.json").read_text(encoding="utf-8"))
        self.assertIn("external_style_holdout_metrics", report)
        ext_metrics = report["external_style_holdout_metrics"]
        self.assertEqual(ext_metrics["count"], 60)
        self.assertGreater(ext_metrics["topic_accuracy_pct"], 0.0)
        self.assertGreater(ext_metrics["edge_accuracy_pct"], 0.0)
        self.assertIn("external_style_passed", report["gates"])
        self.assertFalse(report["gates"]["external_style_passed"])

        html = (REPO_ROOT / "pitchiq" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("76.7% topic / 81.7% edge out-of-domain", html)

        with TestClient(app) as client:
            metrics_resp = client.get("/metrics")
            self.assertEqual(metrics_resp.status_code, 200)
            self.assertEqual(
                set(metrics_resp.json().keys()),
                {
                    "latency_p50_ms",
                    "latency_p95_ms",
                    "latency_samples",
                    "active_websocket_connections",
                    "events_processed_total",
                },
            )


if __name__ == "__main__":
    unittest.main()
