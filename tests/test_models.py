"""
Tests for native LightGBM text model loading, metadata, and inference
"""

import unittest
import os
import json
import numpy as np
import lightgbm as lgb
from pitchiq.engine.simulator import simulator

class TestModelInference(unittest.TestCase):
    def test_native_model_file_exists(self):
        """Verifies native text format model and metadata exist without pickle."""
        saved_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pitchiq", "models", "saved")
        txt_path = os.path.join(saved_dir, "ball_outcome_model.txt")
        meta_path = os.path.join(saved_dir, "model_meta.json")

        self.assertTrue(os.path.exists(txt_path), "ball_outcome_model.txt must exist")
        self.assertTrue(os.path.exists(meta_path), "model_meta.json must exist")

        with open(meta_path, "r") as f:
            meta = json.load(f)
        self.assertEqual(meta.get("format"), "LightGBM Native Booster Text Format")
        self.assertTrue(len(meta.get("model_version", "")) > 0, "Model version must be specified")
        self.assertGreaterEqual(len(meta.get("feature_cols", [])), 22, "Causal player & venue features must be present")

    def test_model_differentiates_batter_skill(self):
        """Verifies causal player priors allow distinguishing an established batter from a tailender."""
        base_state = {
            "innings": 1, "over": 10, "ball": 3,
            "current_score": 82, "wickets": 2, "balls_remaining": 57,
            "crr": 7.8, "target": 0, "runs_needed": 0, "rrr": 0.0,
            "batter_hand": "RHB", "bowler_type": "Right-arm Pace",
            "bowler": "JJ Bumrah", "venue": "Wankhede Stadium",
        }
        probs_star = simulator.get_ball_outcome_probs({**base_state, "batter": "V Kohli"})
        probs_tail = simulator.get_ball_outcome_probs({**base_state, "batter": "TA Boult"})
        self.assertFalse(
            np.allclose(probs_star, probs_tail, atol=1e-4),
            "Model must distinguish between established batter and tailender via causal skill priors",
        )

    def test_model_predict_normalization(self):
        """Verifies LightGBM model outputs 9 normalized probabilities summing to 1.0."""
        state = {
            "innings": 1,
            "over": 5,
            "ball": 2,
            "current_score": 45,
            "wickets": 1,
            "balls_remaining": 88,
            "crr": 8.65,
            "target": 0,
            "runs_needed": 0,
            "rrr": 0.0,
            "batter_hand": "RHB",
            "bowler_type": "Right-arm Pace",
            "venue": "Wankhede Stadium"
        }
        probs = simulator.get_ball_outcome_probs(state)
        self.assertEqual(len(probs), 9)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=3)

if __name__ == "__main__":
    unittest.main()
