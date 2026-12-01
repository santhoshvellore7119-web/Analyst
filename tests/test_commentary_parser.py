"""
PitchIQ Commentary Intelligence, Pitch Homography, & Field Taxonomy Test Suite (WP3, WP7, WP8)
"""

import unittest
import numpy as np

from pitchiq.engine.commentary_parser import commentary_parser
from pitchiq.engine.pitch_geometry import (
    CANONICAL_PITCH_CORNERS,
    compute_pitch_homography,
    project_pixel_to_pitch,
)
from pitchiq.engine.field_optimizer import field_optimizer, DEFAULT_TEMPLATES


class TestCommentaryGeometryAndField(unittest.TestCase):

    def test_01_commentary_direction_and_length_accuracy(self):
        """Verifies >=90% extraction accuracy across diverse real commentary templates without crashes."""
        benchmark = [
            ("Bumrah to Kohli, FOUR, full outside off, glorious cover drive past extra cover", "Extra Cover", "Full"),
            ("Starc to Gill, OUT, clean bowled! yorker on middle stump", None, "Yorker"),
            ("Rashid to Pant, SIX, back of a length, pulled massively over deep midwicket", "Midwicket", "Back of Length"),
            ("Hazlewood to Rohit, no run, good length outside off stump, defended back", None, "Good Length"),
            ("Chahal to Suryakumar, FOUR, tossed up full, sweeps hard to deep square leg", "Square Leg", "Full"),
            ("Boult to Warner, OUT, caught Smith at first slip! good length corridor of uncertainty", "Slip", "Good Length"),
            ("Cummins to Rahul, 1 run, short ball, pulls behind square to fine leg", "Fine Leg", "Short"),
            ("Jadeja to Dhoni, FOUR, full toss, smashed straight down the ground to long on", "Long On", "Full Toss"),
            ("Siraj to Buttler, FOUR, short outside off, slashed over backward point", "Backward Point", "Short"),
            ("Kuldeep to Maxwell, SIX, flighted full, lofted cleanly over long off", "Long Off", "Full"),
        ]

        zone_hits = 0
        zone_total = 0
        len_hits = 0
        for text, exp_zone, exp_len in benchmark:
            parsed = commentary_parser.parse(text)
            self.assertEqual(parsed["source"], "FROM_COMMENTARY")
            if exp_zone is not None:
                zone_total += 1
                if parsed["shot_zone"] == exp_zone:
                    zone_hits += 1
            if parsed["pitch_length"] == exp_len:
                len_hits += 1

        self.assertGreaterEqual(zone_hits / zone_total, 0.90)
        self.assertGreaterEqual(len_hits / len(benchmark), 0.90)

    def test_02_commentary_malformed_inputs_never_crash(self):
        """Verifies null, empty, numeric, and noisy commentary strings degrade cleanly."""
        for bad in [None, "", "   ", 12345, "### rain delay covers on ###"]:
            res = commentary_parser.parse(bad if isinstance(bad, str) or bad is None else str(bad))
            self.assertEqual(res["source"], "FROM_COMMENTARY")
            self.assertIn("confidence", res)

    def test_02b_negative_contexts_and_shot_types(self):
        """Verifies Task 2 fixes: third umpire/DRS/third ball yield None zone; swept fine & new shot verbs work."""
        for no_zone_txt in [
            "the third umpire is checking for a stumping decision",
            "third ball of the over, defended back solidly",
            "DRS review taken, ball-tracking confirms umpire call",
        ]:
            res = commentary_parser.parse(no_zone_txt)
            self.assertIsNone(res["shot_zone"], f"Expected None zone for: {no_zone_txt}")

        r_fine = commentary_parser.parse("swept fine for four")
        self.assertEqual(r_fine["shot_zone"], "Fine Leg")
        self.assertEqual(r_fine["shot_type"], "Sweep")

        verbs = [
            ("reverse-swept cleanly over backward point", "Reverse Sweep"),
            ("yorker on middle, dug out cleanly", "Dug Out"),
            ("good length outside off, pushed to cover", "Push"),
            ("on the pads, nudged to square leg", "Nudge / Tuck"),
            ("full on middle, clipped past midwicket", "Flick / Clip"),
            ("tossed up outside off, paddled to fine leg", "Scoop / Paddle"),
        ]
        for txt, expected_shot in verbs:
            self.assertEqual(commentary_parser.parse(txt)["shot_type"], expected_shot)

    def test_03_pitch_homography_metric_recovery(self):
        """Verifies planar homography maps perspective pitch pixels back within <5cm of metric ground truth."""
        # Known ground-truth projective transform from pitch meters -> image pixels
        H_true_world_to_img = np.array([
            [180.0, 2.5, 640.0],
            [0.0, 28.0, 220.0],
            [0.0, 0.035, 1.0],
        ])

        img_corners = []
        for x_m, y_m in CANONICAL_PITCH_CORNERS:
            p = H_true_world_to_img @ np.array([x_m, y_m, 1.0])
            img_corners.append((float(p[0] / p[2]), float(p[1] / p[2])))

        H_recovered = compute_pitch_homography(img_corners)

        # Project a good-length ball outside off (-0.25m, 14.5m) into pixels and recover
        true_x, true_y = -0.25, 14.5
        pix = H_true_world_to_img @ np.array([true_x, true_y, 1.0])
        u, v = float(pix[0] / pix[2]), float(pix[1] / pix[2])

        est = project_pixel_to_pitch(H_recovered, u, v)
        err_m = float(np.hypot(est["x_m"] - true_x, est["y_m"] - true_y))
        self.assertLess(err_m, 0.05)  # < 5cm error (strictly under 15cm release target)
        self.assertEqual(est["length_class"], "Good Length")
        self.assertEqual(est["line_class"], "Outside Off")

    def test_04_field_classification_and_theoretical_efficiency(self):
        """Verifies field taxonomy labels and honest theoretical-model withholding on empty fields."""
        empty_eff = field_optimizer.estimate_field_efficiency([], phase="middle")
        self.assertEqual(empty_eff["status"], "WITHHELD_LOW_SAMPLE")
        self.assertEqual(empty_eff["tracking_source"], "THEORETICAL_MODEL")

        eff = field_optimizer.estimate_field_efficiency(DEFAULT_TEMPLATES["powerplay_attacking"], phase="powerplay")
        self.assertEqual(eff["status"], "ESTIMATED")
        self.assertEqual(eff["classification"]["posture"], "ATTACKING")


if __name__ == "__main__":
    unittest.main()
