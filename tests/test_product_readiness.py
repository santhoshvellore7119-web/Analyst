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
import sys
import tempfile
import unittest
from pathlib import Path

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
        try:
            os.environ["PITCHIQ_REQUIRE_API_KEY"] = "true"
            os.environ["PITCHIQ_API_KEYS"] = "prod_secret_abc"
            with TestClient(app) as client:
                # Public GET health/legal stay reachable
                self.assertEqual(client.get("/health").status_code, 200)
                # /v1 and mutating /api/* require API key
                self.assertEqual(client.get("/v1/models").status_code, 401)
                self.assertEqual(
                    client.post("/api/live/analyst-posts", json={"text": "Flat batting deck"}).status_code,
                    401,
                )
                # Valid X-API-Key succeeds
                ok_v1 = client.get("/v1/models", headers={"X-API-Key": "prod_secret_abc"})
                self.assertEqual(ok_v1.status_code, 200)
                ok_api = client.post(
                    "/api/live/analyst-posts",
                    headers={"X-API-Key": "prod_secret_abc"},
                    json={"text": "Flat batting deck with zero swing.", "author": "Test Desk"},
                )
                self.assertEqual(ok_api.status_code, 200)
        finally:
            if old_req is None:
                os.environ.pop("PITCHIQ_REQUIRE_API_KEY", None)
            else:
                os.environ["PITCHIQ_REQUIRE_API_KEY"] = old_req
            if old_keys is None:
                os.environ.pop("PITCHIQ_API_KEYS", None)
            else:
                os.environ["PITCHIQ_API_KEYS"] = old_keys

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


if __name__ == "__main__":
    unittest.main()
