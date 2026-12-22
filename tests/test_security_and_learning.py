"""
Security, Reliability & Fast Continuous Learning Tests for PitchIQ.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.api.server import app, validate_production_security_config
from pitchiq.engine.nl_query import query_engine
from pitchiq.engine.persistence import RuntimeStore
from pitchiq.engine.simulator import simulator
from pitchiq.models.continuous_learner import continuous_learner


class TestSecurityAndFastLearning(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        import pitchiq.engine.persistence as persistence_mod
        import pitchiq.api.server as server_mod
        import pitchiq.models.continuous_learner as cl_mod

        self._orig_store = persistence_mod.runtime_store
        self._iso_store = RuntimeStore(db_path=os.path.join(self._tmp.name, "sec_learn.db"))
        persistence_mod.runtime_store = self._iso_store
        server_mod.runtime_store = self._iso_store
        server_mod._RATE_BUCKETS.clear()

        self._orig_ledger = continuous_learner.ledger_path
        self._orig_rt_priors = cl_mod.RUNTIME_PRIORS_PATH
        continuous_learner.ledger_path = os.path.join(self._tmp.name, "ledger.json")
        cl_mod.RUNTIME_PRIORS_PATH = os.path.join(self._tmp.name, "runtime_priors.json")

    def tearDown(self):
        import pitchiq.engine.persistence as persistence_mod
        import pitchiq.api.server as server_mod
        import pitchiq.models.continuous_learner as cl_mod

        persistence_mod.runtime_store = self._orig_store
        server_mod.runtime_store = self._orig_store
        server_mod._RATE_BUCKETS.clear()
        continuous_learner.ledger_path = self._orig_ledger
        cl_mod.RUNTIME_PRIORS_PATH = self._orig_rt_priors
        self._tmp.cleanup()

    def test_01_http_security_headers_and_oversized_import_rejected(self):
        with TestClient(app) as client:
            resp = client.get("/api/auth/session")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
            self.assertEqual(resp.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin")
            self.assertEqual(resp.headers.get("Cache-Control"), "no-store")

            # Reject oversized >5MB payload cleanly with HTTP 413
            oversized = "x" * (5 * 1024 * 1024 + 64)
            big_resp = client.post("/api/coach/import", json={"content": oversized, "file_format": "csv"})
            self.assertEqual(big_resp.status_code, 413)

    def test_02_websocket_auth_enforced_when_production(self):
        with TestClient(app) as client:
            with patch.dict(os.environ, {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "ws-secret-key"}):
                with self.assertRaises(Exception):
                    with client.websocket_connect("/ws/live"):
                        pass

                with client.websocket_connect("/ws/live", headers={"X-API-Key": "ws-secret-key"}) as ws:
                    ws.send_text('{"command": "PAUSE"}')

    def test_03_sql_comment_obfuscation_rejected(self):
        res1 = query_engine.execute_safe_sql("/* innocent */ DROP TABLE matches")
        self.assertFalse(res1["success"])

        res2 = query_engine.execute_safe_sql("SELECT 1 -- comment\n; DROP TABLE deliveries")
        self.assertFalse(res2["success"])

    def test_04_fast_online_bayesian_prior_learning_and_hot_reload(self):
        with TestClient(app) as client:
            csv_body = (
                "innings,over,ball,batter,bowler,bowler_type,runs_batter,extra_runs,extra_type,is_wicket,wicket_kind\n"
                + "\n".join(
                    f"1,{i // 6},{(i % 6) + 1},FastLearner Bat,FastLearner Bowl,Right-arm Pace,6,0,,0,"
                    for i in range(30)
                )
            )
            imp = client.post(
                "/api/coach/import",
                json={"content": csv_body, "file_format": "csv", "match_id": "FAST_LEARN_01"},
            )
            self.assertEqual(imp.status_code, 200)
            body = imp.json()
            self.assertEqual(body["fast_learning"]["deliveries_processed"], 30)
            self.assertGreaterEqual(body["fast_learning"]["priors_updated"], 2)

            # Verify priors updated smoothly with Bayesian shrinkage (C=30):
            # 30 balls of all 6s (600 SR) shrunk with C=30 default 128 SR -> ~364.0 SR (not raw 600!)
            self.assertIn("FastLearner Bat", simulator.batter_priors)
            bat_sr = simulator.batter_priors["FastLearner Bat"]["sr"]
            self.assertGreater(bat_sr, 300.0)
            self.assertLess(bat_sr, 400.0)

            # Direct /api/model/learn-fast endpoint also succeeds cleanly
            fast_resp = client.post("/api/model/learn-fast", params={"match_id": "FAST_LEARN_01"})
            self.assertEqual(fast_resp.status_code, 200)
            self.assertEqual(fast_resp.json()["status"], "ONLINE_PRIORS_UPDATED")

    def test_05_server_managed_cookie_session_csrf_expiration_and_revocation(self):
        strong_key = "strong-prod-key-123456"
        with patch.dict(
            os.environ,
            {
                "PITCHIQ_ENV": "production",
                "PITCHIQ_API_KEYS": strong_key,
                "PITCHIQ_REQUIRE_API_KEY": "true",
                "PITCHIQ_COOKIE_SECURE": "false",
            },
        ):
            with TestClient(app) as client:
                # 1. Unauthenticated protected route fails with 401
                unauth = client.get("/api/live/status")
                self.assertEqual(unauth.status_code, 401)

                # 2. Invalid login key fails with 401
                bad_login = client.post("/api/auth/login", json={"api_key": "wrong-key-1234567890"})
                self.assertEqual(bad_login.status_code, 401)

                # 3. Valid login sets HttpOnly, SameSite=lax cookie and returns csrf_token
                login = client.post("/api/auth/login", json={"api_key": strong_key})
                self.assertEqual(login.status_code, 200)
                set_cookie = login.headers.get("set-cookie", "").lower()
                self.assertIn("pitchiq_session=", set_cookie)
                self.assertIn("httponly", set_cookie)
                self.assertIn("samesite=lax", set_cookie)
                csrf_token = login.json().get("csrf_token")
                self.assertTrue(csrf_token)

                # 4. GET /api/auth/session confirms active cookie session
                sess = client.get("/api/auth/session")
                self.assertEqual(sess.status_code, 200)
                self.assertTrue(sess.json()["authenticated"])
                self.assertEqual(sess.json()["csrf_token"], csrf_token)

                # 5. Cookie-authenticated mutation WITHOUT or WRONG X-CSRF-Token is rejected (403)
                csv_payload = {
                    "content": "innings,over,ball,batter,bowler,bowler_type,runs_batter,extra_runs,extra_type,is_wicket,wicket_kind\n1,0,1,A,B,Pace,1,0,,0,",
                    "file_format": "csv",
                    "match_id": "CSRF_TEST_01",
                }
                no_csrf = client.post("/api/coach/import", json=csv_payload)
                self.assertEqual(no_csrf.status_code, 403)

                bad_csrf = client.post(
                    "/api/coach/import",
                    json=csv_payload,
                    headers={"X-CSRF-Token": "forged-csrf-token"},
                )
                self.assertEqual(bad_csrf.status_code, 403)

                # 6. Cookie-authenticated mutation WITH valid X-CSRF-Token succeeds
                good_csrf = client.post(
                    "/api/coach/import",
                    json=csv_payload,
                    headers={"X-CSRF-Token": csrf_token},
                )
                self.assertEqual(good_csrf.status_code, 200)

                # 7. Logout revokes the active session
                logout = client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_token})
                self.assertEqual(logout.status_code, 200)
                after_logout = client.get("/api/live/status")
                self.assertEqual(after_logout.status_code, 401)

                # 8. Revoke-all invalidates all issued sessions
                login2 = client.post("/api/auth/login", json={"api_key": strong_key})
                self.assertEqual(login2.status_code, 200)
                csrf2 = login2.json()["csrf_token"]
                revoke_all = client.post("/api/auth/revoke-all", headers={"X-CSRF-Token": csrf2})
                self.assertEqual(revoke_all.status_code, 200)
                self.assertEqual(client.get("/api/live/status").status_code, 401)

        # 9. Expired session is rejected once current time passes expires_at
        expired_sess = self._iso_store.create_auth_session("fp1234", ttl_seconds=60)
        with patch("pitchiq.engine.persistence.time.time", return_value=expired_sess["expires_at"] + 5):
            self.assertIsNone(self._iso_store.validate_auth_session(expired_sess["session_token"]))

    def test_06_no_browser_storage_of_master_credentials(self):
        html = (REPO_ROOT / "pitchiq" / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("localStorage.setItem('pitchiq_api_key'", html)
        self.assertNotIn("localStorage.setItem(\"pitchiq_api_key\"", html)
        self.assertNotIn("localStorage.getItem('pitchiq_api_key'", html)
        self.assertNotIn("localStorage.setItem('pitchiq_llm_key'", html)
        self.assertNotIn("sessionStorage.setItem('pitchiq_api_key'", html)
        self.assertNotIn("sessionStorage.setItem('pitchiq_llm_key'", html)
        self.assertIn("/api/auth/login", html)
        self.assertIn("X-CSRF-Token", html)

    def test_07_production_security_config_validation_and_deployment_files(self):
        # Missing keys in production -> RuntimeError
        with patch.dict(os.environ, {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": ""}, clear=False):
            with self.assertRaises(RuntimeError):
                validate_production_security_config()

        # Weak/default fallback key -> RuntimeError
        with patch.dict(os.environ, {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "change-this-demo-key"}, clear=False):
            with self.assertRaises(RuntimeError):
                validate_production_security_config()

        # Short key (<16 chars) -> RuntimeError
        with patch.dict(os.environ, {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "short-key"}, clear=False):
            with self.assertRaises(RuntimeError):
                validate_production_security_config()

        # Disabled API key requirement in production -> RuntimeError
        with patch.dict(
            os.environ,
            {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "strong-prod-key-123456", "PITCHIQ_REQUIRE_API_KEY": "false"},
            clear=False,
        ):
            with self.assertRaises(RuntimeError):
                validate_production_security_config()

        # Valid strong production config -> passes
        with patch.dict(
            os.environ,
            {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "strong-prod-key-123456", "PITCHIQ_REQUIRE_API_KEY": "true"},
            clear=False,
        ):
            validate_production_security_config()

        # Deployment configuration enforcement
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("--workers 1", dockerfile)
        self.assertNotIn("--forwarded-allow-ips=*", dockerfile)
        self.assertNotIn("forwarded-allow-ips \"*\"", dockerfile)
        self.assertIn("PITCHIQ_TRUSTED_PROXIES", dockerfile)
        self.assertNotIn("change-this-demo-key", compose)
        self.assertNotIn(".env.example", compose)


if __name__ == "__main__":
    unittest.main()
