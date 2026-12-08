"""Tests for Task 6: Production hardening (CORS, API keys, rate limiting, SQL guard, legal, rollback, staging replay)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from pitchiq.api.server import _RATE_BUCKETS, app
from pitchiq.engine.nl_query import PitchIQQueryEngine
from pitchiq.models.versioning import list_versions, rollback_model, snapshot_current_model
from scripts.staging_replay_check import run_staging_replay_check

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestProductionHardening(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        _RATE_BUCKETS.clear()

    def tearDown(self):
        os.environ.pop("PITCHIQ_API_KEYS", None)
        os.environ.pop("PITCHIQ_REQUIRE_API_KEY", None)
        os.environ.pop("PITCHIQ_RATE_LIMIT_PER_MIN", None)
        _RATE_BUCKETS.clear()

    def test_01_health_metrics_and_legal_routes(self):
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "healthy")

        m = self.client.get("/metrics")
        self.assertEqual(m.status_code, 200)
        self.assertIn("latency_p50_ms", m.json())

        legal_html = self.client.get("/legal")
        self.assertEqual(legal_html.status_code, 200)
        self.assertIn("ODC-By", legal_html.text)
        self.assertIn("not", legal_html.text.lower())

        legal_json = self.client.get("/api/legal")
        self.assertEqual(legal_json.status_code, 200)
        self.assertIn("cricsheet_attribution", legal_json.json())
        self.assertIn("not_a_betting_tool", legal_json.json())

    def test_02_cors_restriction_and_v1_api_key_rate_limit(self):
        # CORS restricts disallowed origins (Access-Control-Allow-Origin omitted for evil origin)
        preflight = self.client.get("/health", headers={"Origin": "https://evil.example.com"})
        self.assertNotIn("access-control-allow-origin", {k.lower() for k in preflight.headers.keys()})

        allowed = self.client.get("/health", headers={"Origin": "http://localhost:8000"})
        self.assertEqual(allowed.headers.get("access-control-allow-origin"), "http://localhost:8000")

        # API Key enforcement when PITCHIQ_API_KEYS is set
        os.environ["PITCHIQ_API_KEYS"] = "secret-prod-key"
        unauth = self.client.get("/v1/models")
        self.assertEqual(unauth.status_code, 401)

        auth_ok = self.client.get("/v1/models", headers={"X-API-Key": "secret-prod-key"})
        self.assertEqual(auth_ok.status_code, 200)

        # Sliding-window rate limit enforcement
        os.environ["PITCHIQ_RATE_LIMIT_PER_MIN"] = "2"
        _RATE_BUCKETS.clear()
        r1 = self.client.get("/v1/models", headers={"X-API-Key": "secret-prod-key"})
        r2 = self.client.get("/v1/models", headers={"X-API-Key": "secret-prod-key"})
        r3 = self.client.get("/v1/models", headers={"X-API-Key": "secret-prod-key"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r3.status_code, 429)

    def test_03_sql_guard_blocks_injection_and_ddl(self):
        qe = PitchIQQueryEngine()
        for bad_sql in [
            "DROP TABLE deliveries;",
            "SELECT * FROM deliveries; DELETE FROM matches",
            "SELECT * FROM (DELETE FROM matches RETURNING *)",
            "COPY deliveries TO '/tmp/out.csv'",
        ]:
            res = qe.execute_safe_sql(bad_sql)
            self.assertFalse(res["success"], f"SQL guard should block: {bad_sql}")

    def test_04_model_versioning_and_one_command_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "ball_outcome_model.txt"
            model_file.write_text("version_1_tree", encoding="utf-8")
            v1 = snapshot_current_model(version_id="v_20260101_001", saved_dir=tmp, note="v1")

            model_file.write_text("version_2_tree", encoding="utf-8")
            v2 = snapshot_current_model(version_id="v_20260102_002", saved_dir=tmp, note="v2")
            self.assertEqual(list_versions(os.path.join(tmp, "versions")), [v1, v2])

            rb = rollback_model(saved_dir=tmp)
            self.assertTrue(rb["success"])
            self.assertEqual(rb["rolled_back_to"], v1)
            self.assertEqual(model_file.read_text(encoding="utf-8"), "version_1_tree")

    def test_05_staging_replay_check_deterministic(self):
        res = run_staging_replay_check()
        self.assertTrue(res["deterministic_identical"])
        self.assertEqual(res["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
