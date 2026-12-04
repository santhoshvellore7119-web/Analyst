"""
End-to-end tests for PitchIQ Grassroots Coach MVP:
1. Manual scorer submit, undo, edit-ball replay, innings transition & SQLite persistence.
2. Evidence-backed Coach & Scouting Report (batting, bowling, concession zones, WPA turning points,
   small-sample safeguards, cross-match academy trends) & MD/HTML/JSON exports.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.api.server import app
from pitchiq.engine.adapters import ManualScorerAdapter
from pitchiq.engine.live_feed import live_feed
from pitchiq.engine.persistence import RuntimeStore


class TestGrassrootsCoachMVP(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_store = live_feed.manual_scorer
        self._test_db = os.path.join(self._tmp.name, "coach_mvp_test.db")
        # Swap runtime_store singleton path cleanly for isolated persistence testing
        import pitchiq.engine.persistence as persistence_mod
        import pitchiq.engine.coach_report as coach_mod
        import pitchiq.api.server as server_mod

        self._orig_runtime = persistence_mod.runtime_store
        self._isolated_store = RuntimeStore(db_path=self._test_db)
        persistence_mod.runtime_store = self._isolated_store
        coach_mod.runtime_store = self._isolated_store
        server_mod.runtime_store = self._isolated_store

    def tearDown(self):
        import pitchiq.engine.persistence as persistence_mod
        import pitchiq.engine.coach_report as coach_mod
        import pitchiq.api.server as server_mod

        persistence_mod.runtime_store = self._orig_runtime
        coach_mod.runtime_store = self._orig_runtime
        server_mod.runtime_store = self._orig_runtime
        live_feed.manual_scorer = self._orig_store
        self._tmp.cleanup()

    def test_01_scorer_undo_edit_innings_and_sqlite_reload(self):
        with TestClient(app) as client:
            rst = client.post(
                "/api/scorer/reset",
                params={
                    "match_id": "ACADEMY_FINAL_01",
                    "format": "T20",
                    "team1": "North Academy",
                    "team2": "South Club",
                    "venue": "Oval B",
                },
            )
            self.assertEqual(rst.status_code, 200)

            balls = [
                {"batter": "A Sharma", "bowler": "R Khan", "runs_batter": 0, "shot_zone": "Extra Cover", "pitch_length": "Good"},
                {"batter": "A Sharma", "bowler": "R Khan", "runs_batter": 0, "shot_zone": "Mid-Off", "pitch_length": "Full"},
                {"batter": "A Sharma", "bowler": "R Khan", "runs_batter": 4, "shot_zone": "Backward Point", "pitch_length": "Short"},
                {"batter": "A Sharma", "bowler": "R Khan", "runs_batter": 0, "extra_runs": 1, "extra_type": "wide"},
                {"batter": "A Sharma", "bowler": "R Khan", "runs_batter": 0, "is_wicket": True, "wicket_kind": "caught", "new_batter": "K Verma", "pitch_length": "Short"},
            ]
            for b in balls:
                resp = client.post("/api/scorer/submit", json=b)
                self.assertEqual(resp.status_code, 200)

            sc = client.get("/api/scorer/scorecard").json()["scorecard"]
            inn1 = sc["innings"][0]
            self.assertEqual(inn1["total_runs"], 5)
            self.assertEqual(inn1["wickets"], 1)
            self.assertEqual(inn1["legal_balls"], 4)

            # Undo last ball (the wicket)
            undo_resp = client.post("/api/scorer/undo")
            self.assertEqual(undo_resp.status_code, 200)
            sc_after_undo = undo_resp.json()["scorecard"]
            self.assertEqual(sc_after_undo["innings"][0]["wickets"], 0)
            self.assertEqual(sc_after_undo["innings"][0]["legal_balls"], 3)

            # Edit ball #2 (dot -> 6) and verify cumulative replay updates runs cleanly (0 + 6 + 4 + 1w = 11)
            edit_resp = client.put("/api/scorer/ball/2", json={"runs_batter": 6, "shot_zone": "Midwicket"})
            self.assertEqual(edit_resp.status_code, 200)
            sc_after_edit = edit_resp.json()["scorecard"]
            self.assertEqual(sc_after_edit["innings"][0]["total_runs"], 11)

            # Transition to Innings 2 (target automatically set to 12)
            nxt = client.post("/api/scorer/innings/complete")
            self.assertEqual(nxt.status_code, 200)
            nxt_sc = nxt.json()["scorecard"]
            self.assertEqual(nxt_sc["current_innings"], 2)
            self.assertEqual(len(nxt_sc["innings"]), 2)
            self.assertEqual(nxt_sc["innings"][1]["target"], 12)
            self.assertEqual(nxt_sc["innings"][0]["total_runs"], 11)

            # Score one ball in chase
            client.post("/api/scorer/submit", json={"batter": "S Patel", "bowler": "M Ali", "runs_batter": 4, "shot_zone": "Extra Cover"})

            # Saved matches list & reload after resetting live_feed.manual_scorer
            saved = client.get("/api/scorer/matches").json()["matches"]
            self.assertTrue(any(m["match_id"] == "ACADEMY_FINAL_01" for m in saved))

            live_feed.manual_scorer = ManualScorerAdapter(match_id="OTHER_EMPTY", persist=True)
            reloaded = client.post("/api/scorer/load/ACADEMY_FINAL_01")
            self.assertEqual(reloaded.status_code, 200)
            reloaded_sc = reloaded.json()["scorecard"]
            self.assertEqual(reloaded_sc["current_innings"], 2)
            self.assertEqual(reloaded_sc["innings"][0]["total_runs"], 11)
            self.assertEqual(reloaded_sc["innings"][1]["total_runs"], 4)

    def test_02_coach_report_evidence_trends_and_exports(self):
        with TestClient(app) as client:
            # Match 1 saved to SQLite
            client.post(
                "/api/scorer/reset",
                params={"match_id": "SESSION_1", "format": "T20", "team1": "U19 Blue", "team2": "U19 Gold", "venue": "Net 1"},
            )
            for runs, zone in [(0, None), (0, None), (4, "Extra Cover"), (0, None), (0, None), (0, None)]:
                client.post(
                    "/api/scorer/submit",
                    json={"batter": "Player One", "bowler": "Bowler Left", "bowler_type": "Left-arm Spin", "runs_batter": runs, "shot_zone": zone, "pitch_length": "Good"},
                )
            client.post(
                "/api/scorer/submit",
                json={"batter": "Player One", "bowler": "Bowler Left", "bowler_type": "Left-arm Spin", "runs_batter": 0, "is_wicket": True, "wicket_kind": "lbw", "pitch_length": "Full"},
            )

            # Match 2 saved to SQLite with same batter -> triggers multi-match trends across 2 matches
            client.post(
                "/api/scorer/reset",
                params={"match_id": "SESSION_2", "format": "T20", "team1": "U19 Blue", "team2": "City XI", "venue": "Main Pitch"},
            )
            for runs, zone in [(4, "Midwicket"), (6, "Midwicket"), (1, "Long-On")]:
                client.post(
                    "/api/scorer/submit",
                    json={"batter": "Player One", "bowler": "Bowler Fast", "bowler_type": "Right-arm Pace", "runs_batter": runs, "shot_zone": zone, "pitch_length": "Short"},
                )

            rep = client.get("/api/coach/report", params={"match_id": "SESSION_1"}).json()
            self.assertTrue(rep["ready"])
            self.assertEqual(rep["match_overview"]["deliveries_analyzed"], 7)
            self.assertEqual(rep["match_overview"]["provenance"], "MANUAL_SCORED")
            # Batting notes mention high dot rate & dismissal pattern
            bat_p1 = [b for b in rep["batting_report"] if b["batter"] == "Player One"][0]
            notes_joined = " ".join(bat_p1["coaching_notes"])
            self.assertIn("dot-ball", notes_joined.lower())
            self.assertIn("lbw", notes_joined.lower())
            self.assertIn("Left-arm Spin", notes_joined)
            # Turning points recorded from timeline WP swings
            self.assertGreaterEqual(len(rep["turning_points"]), 1)
            # Multi-match trend sees Player One in 2 saved matches
            p1_trend = [t for t in rep["multi_match_trends"] if t["player"] == "Player One"][0]
            self.assertEqual(p1_trend["matches_recorded"], 2)
            self.assertEqual(p1_trend["runs"], 15)
            self.assertEqual(p1_trend["balls_faced"], 10)

            # Small-sample safeguard on SESSION_2 (3 balls < 6)
            rep2 = client.get("/api/coach/report", params={"match_id": "SESSION_2"}).json()
            p1_s2_notes = " ".join(rep2["batting_report"][0]["coaching_notes"])
            self.assertIn("Small sample", p1_s2_notes)

            # Markdown, HTML, JSON export checks
            md_resp = client.get("/api/coach/report/export", params={"match_id": "SESSION_1", "format": "md"})
            self.assertEqual(md_resp.status_code, 200)
            self.assertIn("PitchIQ Coach & Scouting Report", md_resp.text)
            self.assertIn("Player One", md_resp.text)

            html_resp = client.get("/api/coach/report/export", params={"match_id": "SESSION_1", "format": "html"})
            self.assertEqual(html_resp.status_code, 200)
            self.assertIn("window.print()", html_resp.text)

            bad_fmt = client.get("/api/coach/report/export", params={"match_id": "SESSION_1", "format": "xml"})
            self.assertEqual(bad_fmt.status_code, 422)

            # Pre-Match Scouting Dossier & Pace-vs-Spin splits across saved academy sessions
            self.assertIn("Spin", bat_p1["pace_vs_spin"])
            scout = client.get("/api/coach/scouting", params={"player": "Player One", "team": "U19 Blue"}).json()
            self.assertTrue(scout["ready"])
            pvs = scout["academy_summary"]["batting"]["pace_vs_spin"]
            self.assertEqual(pvs["Spin"]["balls"], 7)
            self.assertEqual(pvs["Spin"]["runs"], 4)
            self.assertEqual(pvs["Spin"]["dismissals"], 1)
            self.assertEqual(pvs["Pace"]["balls"], 3)
            self.assertEqual(pvs["Pace"]["runs"], 11)
            self.assertEqual(len(scout["academy_summary"]["session_progression"]), 2)

            scout_md = client.get("/api/coach/scouting/export", params={"player": "Player One", "format": "md"})
            self.assertEqual(scout_md.status_code, 200)
            self.assertIn("Pre-Match Scouting & Player Dossier", scout_md.text)

            scout_html = client.get("/api/coach/scouting/export", params={"player": "Player One", "format": "html"})
            self.assertEqual(scout_html.status_code, 200)
            self.assertIn("Session-by-Session Progression", scout_html.text)

            # Data-grounded AI Cricket Analyst Q&A uses recorded Spin stats instead of static templates
            chat_resp = client.post("/api/ai/chat", json={"message": "Why is Player One struggling against spin?"}).json()
            self.assertIn("SQLITE_ACADEMY_RECORDS", chat_resp["evidence_sources"])
            self.assertTrue(any("Spin" in f and "4" in f and "7" in f for f in chat_resp["evidence_facts"]))
            self.assertNotIn("1.8 runs per over", chat_resp["tactical_advice"])

    def test_03_academy_branding_import_backup_restore_demo_pack_and_strike_swap(self):
        import json
        from unittest.mock import patch

        with TestClient(app) as client:
            # 1. Swap strike without recording a delivery
            client.post(
                "/api/scorer/reset",
                params={"match_id": "STRIKE_SWAP_01", "format": "T20", "team1": "Alpha XI", "team2": "Beta XI"},
            )
            client.post("/api/scorer/submit", json={"batter": "Opener A", "non_striker": "Opener B", "bowler": "Pace 1", "runs_batter": 0})
            sw = client.post("/api/scorer/swap-strike")
            self.assertEqual(sw.status_code, 200)
            self.assertEqual(sw.json()["striker"], "Opener B")
            self.assertEqual(sw.json()["non_striker"], "Opener A")

            # 2. Academy branding profile stamps reports & scouting dossiers
            prof = client.put(
                "/api/coach/profile",
                json={"academy_name": "Vellore Cricket Lab", "coach_name": "Coach Santhosh", "city": "Vellore", "contact": "coach@vellorelab.in"},
            )
            self.assertEqual(prof.status_code, 200)
            self.assertEqual(prof.json()["academy_profile"]["academy_name"], "Vellore Cricket Lab")

            # 3. Demo Academy Pack explicit onboarding
            demo = client.post("/api/coach/demo-pack")
            self.assertEqual(demo.status_code, 200)
            demo_ids = {m["match_id"] for m in demo.json()["matches"]}
            self.assertIn("DEMO_ACADEMY_01", demo_ids)
            self.assertIn("DEMO_ACADEMY_02", demo_ids)

            rep_md = client.get("/api/coach/report/export", params={"match_id": "DEMO_ACADEMY_01", "format": "md"})
            self.assertEqual(rep_md.status_code, 200)
            self.assertIn("Vellore Cricket Lab", rep_md.text)
            self.assertIn("Coach Santhosh", rep_md.text)

            scout_html = client.get("/api/coach/scouting/export", params={"player": "A Iyer (U19)", "format": "html"})
            self.assertEqual(scout_html.status_code, 200)
            self.assertIn("Vellore Cricket Lab", scout_html.text)

            # 4. CSV import & Cricsheet JSON import + invalid input rejection
            csv_body = (
                "innings,over,ball,batter,bowler,bowler_type,runs_batter,extra_runs,extra_type,is_wicket,wicket_kind,shot_zone\n"
                "1,0,1,K Rahul,B Kumar,Right-arm Pace,4,0,,0,,Extra Cover\n"
                "1,0,2,K Rahul,B Kumar,Right-arm Pace,0,1,wide,0,,\n"
                "1,0,2,K Rahul,B Kumar,Right-arm Pace,0,0,,1,bowled,\n"
            )
            imp_csv = client.post("/api/coach/import", json={"content": csv_body, "file_format": "csv", "match_id": "IMPORTED_CSV_01", "team1": "Lions", "team2": "Tigers"})
            self.assertEqual(imp_csv.status_code, 200)
            self.assertEqual(imp_csv.json()["deliveries_imported"], 3)

            cricsheet_obj = {
                "info": {"match_type": "T20", "teams": ["Falcons", "Hawks"], "venue": "County Ground"},
                "innings": [{
                    "team": "Falcons",
                    "overs": [{
                        "over": 0,
                        "deliveries": [
                            {"batter": "R Sharma", "bowler": "M Starc", "runs": {"batter": 6, "extras": 0}},
                            {"batter": "R Sharma", "bowler": "M Starc", "runs": {"batter": 1, "extras": 0}},
                        ],
                    }],
                }],
            }
            imp_json = client.post("/api/coach/import", json={"content": json.dumps(cricsheet_obj), "file_format": "json", "match_id": "IMPORTED_CRIC_01"})
            self.assertEqual(imp_json.status_code, 200)
            self.assertEqual(imp_json.json()["deliveries_imported"], 2)

            bad_imp = client.post("/api/coach/import", json={"content": "", "file_format": "csv"})
            self.assertEqual(bad_imp.status_code, 422)

            # 5. Full workspace Backup & Restore roundtrip
            bkp_resp = client.get("/api/coach/backup")
            self.assertEqual(bkp_resp.status_code, 200)
            bundle = bkp_resp.json()
            self.assertEqual(bundle["academy_profile"]["academy_name"], "Vellore Cricket Lab")
            self.assertGreaterEqual(len(bundle["scored_matches"]), 4)

            # Wipe active store into a fresh isolated DB and restore backup
            fresh_db = os.path.join(self._tmp.name, "restored.db")
            restored_store = RuntimeStore(db_path=fresh_db)
            import pitchiq.engine.persistence as persistence_mod
            import pitchiq.engine.coach_report as coach_mod
            import pitchiq.api.server as server_mod
            persistence_mod.runtime_store = restored_store
            coach_mod.runtime_store = restored_store
            server_mod.runtime_store = restored_store

            res_restore = client.post("/api/coach/restore", json={"bundle": bundle})
            self.assertEqual(res_restore.status_code, 200)
            self.assertEqual(res_restore.json()["academy_profile"]["academy_name"], "Vellore Cricket Lab")
            self.assertGreaterEqual(res_restore.json()["matches_restored"], 4)

            # 6. Public auth session check supports production key modal unlock
            with patch.dict(os.environ, {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "academy-secret-99"}):
                unauth = client.get("/api/auth/session")
                self.assertEqual(unauth.status_code, 200)
                self.assertTrue(unauth.json()["auth_required"])
                self.assertFalse(unauth.json()["authenticated"])

                blocked = client.get("/api/coach/profile")
                self.assertEqual(blocked.status_code, 401)

                authed = client.get("/api/auth/session", headers={"X-API-Key": "academy-secret-99"})
                self.assertEqual(authed.status_code, 200)
                self.assertTrue(authed.json()["authenticated"])
                self.assertEqual(authed.json()["academy_profile"]["academy_name"], "Vellore Cricket Lab")

    def test_04_analyst_compare_venue_nl_csv_fan_pulse_and_svg_report(self):
        with TestClient(app) as client:
            # 1. Coach HTML report includes inline SVG scoring zone chart for tagged deliveries
            demo = client.post("/api/coach/demo-pack")
            self.assertEqual(demo.status_code, 200)
            rep_html = client.get("/api/coach/report/export", params={"match_id": "DEMO_ACADEMY_01", "format": "html"})
            self.assertEqual(rep_html.status_code, 200)
            self.assertIn("<svg", rep_html.text)
            self.assertIn("Scoring &amp; Concession Zone Map", rep_html.text)

            # 2. Fan Pulse live summary endpoint
            client.post("/api/scorer/load/DEMO_ACADEMY_01")
            pulse = client.get("/api/fan/pulse")
            self.assertEqual(pulse.status_code, 200)
            pj = pulse.json()
            self.assertIn("headline", pj)
            self.assertIn("chase_equation", pj)
            self.assertIn("share_text", pj)

            # 3. Historical Analyst endpoints (player splits, comparison, venue intel, dynamic NL->SQL CSV export)
            from pitchiq.engine.research_engine import research_engine
            if research_engine.is_ready():
                prof = client.get("/api/analytics/player/V%20Kohli").json()
                self.assertTrue(prof["found"])
                self.assertIn("phase_splits", prof["batting"])
                self.assertIn("innings_splits", prof["batting"])

                cmp_res = client.get("/api/analytics/compare", params={"player_a": "V Kohli", "player_b": "JJ Bumrah"}).json()
                self.assertTrue(cmp_res["ready"])
                self.assertGreaterEqual(len(cmp_res["head_to_head"]), 1)

                ven = client.get("/api/analytics/venue", params={"venue": "Wankhede"}).json()
                self.assertTrue(ven["found"])
                self.assertGreater(ven["par_score"], 0)
                self.assertIn("pace_vs_spin", ven)

                csv_res = client.get("/api/query/nl/export", params={"query": "Bumrah economy", "format": "csv"})
                self.assertEqual(csv_res.status_code, 200)
                self.assertIn("text/csv", csv_res.headers.get("content-type", ""))
                self.assertIn("Bumrah", csv_res.text)

    def test_05_bowling_family_classification_and_new_endpoint_auth(self):
        from unittest.mock import patch
        from pitchiq.engine.coach_report import _classify_bowling_family

        # Guard against classifying pace/medium bowlers containing "slow" as Spin
        self.assertEqual(_classify_bowling_family("right-arm slow-medium"), "Pace")
        self.assertEqual(_classify_bowling_family("left-arm fast-medium"), "Pace")
        self.assertEqual(_classify_bowling_family("Right-arm Pace"), "Pace")
        self.assertEqual(_classify_bowling_family("slow left-arm orthodox"), "Spin")
        self.assertEqual(_classify_bowling_family("left-arm slow"), "Spin")
        self.assertEqual(_classify_bowling_family("right-arm offbreak"), "Spin")
        self.assertEqual(_classify_bowling_family("Leg-spin"), "Spin")
        self.assertEqual(_classify_bowling_family(""), "Unspecified")

        # Confirm EVERY new /api/* endpoint enforces API key auth when keys / production are enabled
        with TestClient(app) as client:
            with patch.dict(os.environ, {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "secret-ops-key"}):
                protected_calls = [
                    ("GET", "/api/analytics/player/V%20Kohli", None),
                    ("GET", "/api/analytics/compare?player_a=V%20Kohli&player_b=RG%20Sharma", None),
                    ("GET", "/api/analytics/venue?venue=Wankhede", None),
                    ("GET", "/api/query/nl/export?query=Top%2010&format=csv", None),
                    ("GET", "/api/fan/pulse", None),
                    ("GET", "/api/coach/profile", None),
                    ("PUT", "/api/coach/profile", {"academy_name": "X"}),
                    ("POST", "/api/coach/import", {"content": ""}),
                    ("POST", "/api/coach/demo-pack", {}),
                    ("GET", "/api/coach/backup", None),
                    ("POST", "/api/coach/restore", {"bundle": {}}),
                    ("POST", "/api/scorer/swap-strike", {}),
                ]
                headers = {"X-API-Key": "secret-ops-key"}
                for method, path, body in protected_calls:
                    r_no_auth = client.request(method, path, json=body) if body is not None else client.request(method, path)
                    self.assertEqual(r_no_auth.status_code, 401, f"{method} {path} must reject unauthenticated requests")

                    r_auth = client.request(method, path, json=body, headers=headers) if body is not None else client.request(method, path, headers=headers)
                    self.assertNotEqual(r_auth.status_code, 401, f"{method} {path} should accept valid X-API-Key")

                # /api/auth/session remains readable without key (returns non-secret booleans)
                sess = client.get("/api/auth/session")
                self.assertEqual(sess.status_code, 200)
                self.assertTrue(sess.json()["auth_required"])
                self.assertFalse(sess.json()["authenticated"])

    def test_06_voice_scorer_nl_agent_and_ai_provider_endpoints(self):
        from unittest.mock import patch
        from pitchiq.engine.ai_provider import resolve_llm_config

        cfg = resolve_llm_config(provider="auto", api_key="AIzaDummyGeminiKey")
        self.assertEqual(cfg["provider"], "gemini")

        with TestClient(app) as client:
            client.post(
                "/api/scorer/reset",
                params={"match_id": "VOICE_MATCH_01", "format": "T20", "team1": "Titans", "team2": "Giants"},
            )
            # 1. Voice-to-ball scoring parses runs, length, shot zone, extras, and wickets cleanly
            v1 = client.post("/api/scorer/voice", json={"text": "Short outside off pulled to midwicket for 4", "batter": "Gill", "bowler": "Siraj"})
            self.assertEqual(v1.status_code, 200)
            p1 = v1.json()["parsed"]
            self.assertEqual(p1["runs_batter"], 4)
            self.assertEqual(p1["shot_zone"], "Midwicket")
            self.assertEqual(p1["pitch_length"], "Short")

            v2 = client.post("/api/scorer/voice", json={"text": "Wide down leg", "batter": "Gill", "bowler": "Siraj"})
            self.assertEqual(v2.status_code, 200)
            self.assertEqual(v2.json()["parsed"]["extra_type"], "wide")
            self.assertEqual(v2.json()["parsed"]["extra_runs"], 1)

            v3 = client.post("/api/scorer/voice", json={"text": "Yorker clean bowled", "batter": "Gill", "bowler": "Siraj", "new_batter": "Miller"})
            self.assertEqual(v3.status_code, 200)
            self.assertTrue(v3.json()["parsed"]["is_wicket"])
            self.assertEqual(v3.json()["parsed"]["wicket_kind"], "bowled")

            # 2. Schema-aware NL->SQL LLM path against real temp DuckDB + enforces SQL safety even without full archive
            import duckdb as _duckdb
            from pitchiq.engine.nl_query import query_engine as _qe
            tmp_duck = os.path.join(self._tmp.name, "nl_agent_test.duckdb")
            _duckdb.connect(tmp_duck).close()
            orig_duck_path = _qe.db_path
            _qe.db_path = tmp_duck
            try:
                with patch("pitchiq.engine.ai_provider.get_provider_status", return_value={"is_llm_available": True, "active_provider": "openai", "active_model": "gpt-4o-mini"}), \
                     patch("pitchiq.engine.ai_provider.generate_text", return_value=("SELECT 1 AS ok_probe", {"provider": "openai", "model": "gpt-4o-mini", "used_llm": True})):
                    nl = client.post("/api/query/nl", json={"query": "Custom complex multi-condition cricket question"})
                    self.assertEqual(nl.status_code, 200)
                    self.assertTrue(nl.json().get("sql_engine", "").startswith("LLM_SCHEMA_AGENT"))
                    self.assertTrue(nl.json()["success"])

                # Unsafe SQL emitted by an LLM must still be blocked by execute_safe_sql
                with patch("pitchiq.engine.ai_provider.get_provider_status", return_value={"is_llm_available": True, "active_provider": "openai", "active_model": "gpt-4o-mini"}), \
                     patch("pitchiq.engine.ai_provider.generate_text", return_value=("DROP TABLE deliveries", {"provider": "openai", "model": "gpt-4o-mini", "used_llm": True})):
                    nl_fallback = client.post("/api/query/nl", json={"query": "Arbitrary question triggering fallback"})
                    self.assertEqual(nl_fallback.status_code, 200)
                    self.assertEqual(nl_fallback.json().get("sql_engine"), "TEMPLATE")
            finally:
                _qe.db_path = orig_duck_path

            # 3. /api/ai/status, /api/ai/test, and auth enforcement on /api/scorer/voice + /api/ai/test
            st = client.get("/api/ai/status")
            self.assertEqual(st.status_code, 200)
            self.assertIn("active_provider", st.json())

            with patch.dict(os.environ, {"PITCHIQ_ENV": "production", "PITCHIQ_API_KEYS": "prod-key-1"}):
                self.assertEqual(client.post("/api/scorer/voice", json={"text": "4"}).status_code, 401)
                self.assertEqual(client.post("/api/ai/test").status_code, 401)


if __name__ == "__main__":
    unittest.main()
