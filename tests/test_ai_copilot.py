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
        self.assertTrue(len(advice["tactical_advice"]) > 15)


if __name__ == "__main__":
    unittest.main()
