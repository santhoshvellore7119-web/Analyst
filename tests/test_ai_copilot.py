"""
Tests for PitchIQ AI Cricket Analyst Copilot.
Verifies integration with Ollama (Claude Code / Qwen) and heuristic analytical engine.
"""

import unittest
from pitchiq.engine.ai_copilot import ai_copilot


class TestAICricketCopilot(unittest.TestCase):
    def test_ball_by_ball_commentary(self):
        delivery = {
            "batter": "V Kohli",
            "bowler": "JJ Bumrah",
            "over": 18,
            "ball": 3,
            "runs_batter": 4,
            "is_wicket": False,
            "extra_type": ""
        }
        commentary = ai_copilot.generate_ball_commentary(delivery)
        self.assertIsInstance(commentary, str)
        self.assertIn("V Kohli", commentary)
        self.assertIn("JJ Bumrah", commentary)
        self.assertTrue(len(commentary) > 10)

    def test_tactical_advice_generation(self):
        state = {
            "batter": "RG Sharma",
            "bowler": "TA Boult",
            "over": 2,
            "ball": 4,
            "current_score": 14,
            "wickets": 0,
            "target": 180,
            "crr": 6.0,
            "rrr": 9.2
        }
        advice = ai_copilot.get_tactical_copilot_advice(state, user_query="What is the powerplay bowling plan?")
        self.assertIsInstance(advice, dict)
        self.assertIn("tactical_advice", advice)
        self.assertIn("key_recommendation", advice)
        self.assertIn("engine", advice)
        self.assertIn("evidence_sources", advice)
        self.assertIn("sample_balls", advice)
        self.assertNotIn("confidence", advice)
        self.assertNotIn("41% dot ball", advice["tactical_advice"])
        self.assertNotIn("1.8 runs per over", advice["tactical_advice"])
        self.assertTrue(len(advice["tactical_advice"]) > 15)

    def test_match_brief_synthesis(self):
        match_details = {
            "match_info": {
                "match_id": "TEST_101",
                "team1": "India",
                "team2": "South Africa",
                "winner": "India",
                "venue": "Kensington Oval",
                "player_of_match": "Top Batter"
            },
            "deliveries": [
                {"innings": 1, "over": 0, "ball": 1, "batter": "Top Batter", "bowler": "Bowler X", "runs_batter": 6, "runs_extras": 0, "total_runs": 6, "is_legal": True, "is_wicket": False},
                {"innings": 1, "over": 0, "ball": 2, "batter": "Top Batter", "bowler": "Bowler X", "runs_batter": 0, "runs_extras": 0, "total_runs": 0, "is_legal": True, "is_wicket": True, "wicket_kind": "bowled"},
            ],
        }
        brief = ai_copilot.synthesize_match_brief(match_details)
        self.assertIn("executive_brief", brief)
        self.assertIn("key_performer", brief)
        self.assertEqual(brief["key_performer"], "Top Batter")
        self.assertNotIn("7.2 RPO", brief["executive_brief"])
        self.assertIn("6/1", brief["executive_brief"])

    def test_ai_copilot_api_endpoints(self):
        from fastapi.testclient import TestClient
        from pitchiq.api.server import app
        client = TestClient(app)

        r_status = client.get("/api/ai/status")
        self.assertEqual(r_status.status_code, 200)
        self.assertIn("active_model", r_status.json())

        r_chat = client.post("/api/ai/chat", json={"message": "Suggest death bowling field"})
        self.assertEqual(r_chat.status_code, 200)
        self.assertIn("tactical_advice", r_chat.json())

if __name__ == "__main__":
    unittest.main()
