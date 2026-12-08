"""
Tests for PitchIQ 3D ball trajectory simulation and LBW protocol
"""

import unittest
from pitchiq.engine.ball_tracking import ball_tracker

class TestBallTracking(unittest.TestCase):
    def test_trajectory_length_and_bounce(self):
        """Verifies physics engine calculates realistic pitch bounce and delivery length."""
        traj = ball_tracker.simulate_delivery(
            speed_kmh=142.0,
            pitch_y=15.2,
            swing_accel=0.8
        )
        self.assertIn("trajectory_3d", traj)
        self.assertGreater(len(traj["trajectory_3d"]), 30)

        # Check pitch point
        p_pt = traj["pitch_point"]
        self.assertIsNotNone(p_pt)
        self.assertAlmostEqual(p_pt["z"], 0.036, delta=0.05) # ball radius on ground

    def test_lbw_verdict_rules(self):
        """Verifies LBW rule: ball pitching outside leg stump cannot be given Out."""
        # Ball pitching outside leg (x > 0.114 m)
        pitch = {"x": 0.25, "y": 15.0, "z": 0.036}
        impact = {"x": 0.0, "y": 18.8, "z": 0.45}
        verdict = ball_tracker.evaluate_lbw(pitch, impact, stump_x=0.0, stump_z=0.45)

        self.assertEqual(verdict["pitching"], "Outside Leg")
        self.assertFalse(verdict["is_out"], "Delivery pitching outside leg must be NOT OUT")

if __name__ == "__main__":
    unittest.main()
