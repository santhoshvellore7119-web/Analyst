"""
Simulator verification tests for PitchIQ.
Covers:
- Missing model files
- Invalid model metadata
- Feature schema mismatch
- Model artifact loading failures
- Reproducible random seeds
- Probability normalization
- Format-specific model routing
- Explicit baseline fallback when no booster is loaded
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.engine.simulator import PitchIQSimulator, simulator


class TestSimulatorVerification(unittest.TestCase):
    def test_01_missing_model_and_invalid_metadata_and_corrupt_artifact(self):
        sim = PitchIQSimulator()

        # Missing model path returns None cleanly
        self.assertIsNone(sim._load_bundle("nonexistent_model_file.txt", None))

        with tempfile.TemporaryDirectory() as tmp:
            corrupt_model = os.path.join(tmp, "corrupt.txt")
            with open(corrupt_model, "w", encoding="utf-8") as f:
                f.write("not a valid lightgbm model")

            # Corrupt LightGBM artifact raises rather than silently faking a loaded model
            with self.assertRaises(Exception):
                sim._load_bundle(corrupt_model, None)

            # Invalid JSON metadata raises JSONDecodeError instead of silently ignoring corruption
            bad_meta = os.path.join(tmp, "bad_meta.json")
            with open(bad_meta, "w", encoding="utf-8") as f:
                f.write("{corrupt-json")

            real_model = str(REPO_ROOT / "pitchiq" / "models" / "saved" / "ball_outcome_model.txt")
            if os.path.exists(real_model):
                with self.assertRaises(json.JSONDecodeError):
                    sim._load_bundle(real_model, bad_meta)

    def test_02_feature_schema_mismatch_raises(self):
        sim = PitchIQSimulator()
        fake_booster = MagicMock()
        fake_booster.num_feature.return_value = 999  # Larger than built 22-feature vector
        sim.format_bundles = {
            "T20": {
                "artifact": "fake.txt",
                "booster": fake_booster,
                "encoders": sim.encoders,
                "venue_par": {},
                "global_par": 165.0,
                "batter_defaults": sim.batter_defaults,
                "bowler_defaults": sim.bowler_defaults,
                "baseline_probs": sim.baseline_probs,
            }
        }
        with self.assertRaises(ValueError):
            sim.get_ball_outcome_probs({"format": "T20", "over": 1, "ball": 1})

        with self.assertRaises(ValueError):
            sim._predict_batch_probs(np.zeros((2, 22), dtype=float), fmt="T20")

    def test_03_reproducible_seed_and_probability_normalization(self):
        state = {
            "format": "T20",
            "innings": 1,
            "over": 5,
            "ball": 3,
            "current_score": 45,
            "wickets": 1,
            "balls_remaining": 87,
            "crr": 8.18,
            "venue": "Wankhede Stadium",
        }
        probs = simulator.get_ball_outcome_probs(state)
        self.assertEqual(len(probs), 9)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)
        self.assertTrue(np.all(probs > 0.0))

        batch = simulator._predict_batch_probs(
            np.vstack([simulator._build_feature_row(state), simulator._build_feature_row(state)]),
            fmt="T20",
        )
        self.assertEqual(batch.shape, (2, 9))
        np.testing.assert_allclose(batch.sum(axis=1), np.ones(2), atol=1e-6)

        res1 = simulator.simulate_innings(state, n_sims=200, seed=42)
        res2 = simulator.simulate_innings(state, n_sims=200, seed=42)
        self.assertEqual(res1["p10"], res2["p10"])
        self.assertEqual(res1["p50"], res2["p50"])
        self.assertEqual(res1["p90"], res2["p90"])
        self.assertEqual(res1["win_probability"], res2["win_probability"])

    def test_04_format_routing_and_unloaded_baseline_fallback(self):
        # Format routing picks matching format bundle when present
        sim = PitchIQSimulator()
        sim.format_bundles = {
            "T20": {"artifact": "t20.txt", "booster": None, "baseline_probs": sim.baseline_probs, "encoders": sim.encoders, "venue_par": {}, "global_par": 165.0, "batter_defaults": sim.batter_defaults, "bowler_defaults": sim.bowler_defaults},
            "ODI": {"artifact": "odi.txt", "booster": None, "baseline_probs": sim.baseline_probs, "encoders": sim.encoders, "venue_par": {}, "global_par": 270.0, "batter_defaults": sim.batter_defaults, "bowler_defaults": sim.bowler_defaults},
            "TEST": {"artifact": "test.txt", "booster": None, "baseline_probs": sim.baseline_probs, "encoders": sim.encoders, "venue_par": {}, "global_par": 340.0, "batter_defaults": sim.batter_defaults, "bowler_defaults": sim.bowler_defaults},
        }
        self.assertEqual(sim._resolve_bundle({"format": "ODI"})["artifact"], "odi.txt")
        self.assertEqual(sim._resolve_bundle({"format": "TEST"})["artifact"], "test.txt")
        self.assertEqual(sim._resolve_bundle({"format": "IPL"})["artifact"], "t20.txt")

        # When no booster is loaded, fallback returns explicit baseline_probs (sum == 1.0)
        sim.model = None
        probs = sim.get_ball_outcome_probs({"format": "T20"})
        np.testing.assert_allclose(probs, sim.baseline_probs, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
