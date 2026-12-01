"""Tests for Task 5: Multi-season walk-forward evaluation and release-gated multi-format registry."""

import json
import os
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestWalkForwardAndMultiFormat(unittest.TestCase):
    def test_01_walk_forward_report_valid(self):
        wf_path = REPO_ROOT / "reports" / "walk_forward_report.json"
        self.assertTrue(wf_path.exists(), f"Missing {wf_path}")
        with open(wf_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        folds = data.get("folds", [])
        self.assertGreaterEqual(len(folds), 3)
        for fold in folds:
            self.assertGreater(fold["test_deliveries"], 10000)
            self.assertLess(fold["model_logloss"], fold["baseline_logloss"])
            self.assertTrue(fold["bootstrap_vs_baseline"]["excludes_zero"])

    def test_02_multiformat_gate_consistency_and_api(self):
        mf_path = REPO_ROOT / "reports" / "multiformat_evaluation.json"
        reg_path = REPO_ROOT / "pitchiq" / "models" / "saved" / "format_registry.json"
        self.assertTrue(mf_path.exists(), f"Missing {mf_path}")
        self.assertTrue(reg_path.exists(), f"Missing {reg_path}")

        with open(mf_path, "r", encoding="utf-8") as f:
            mf = json.load(f)
        with open(reg_path, "r", encoding="utf-8") as f:
            reg = json.load(f)

        formats = reg.get("formats", {})
        self.assertIn("IPL", formats)
        self.assertIn("ODI", formats)
        self.assertIn("TEST", formats)

        # Gate invariant: ui_enabled MUST match gates.all_passed cleanly
        for fmt in ("ODI", "TEST"):
            eval_entry = mf.get("formats", {}).get(fmt, {})
            if "gates" in eval_entry:
                self.assertEqual(
                    bool(formats[fmt]["ui_enabled"]),
                    bool(eval_entry["gates"]["all_passed"]),
                    f"{fmt} ui_enabled must strictly match quantitative gate result",
                )

        from pitchiq.api.server import app
        client = TestClient(app)
        resp = client.get("/api/models/formats")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("formats", resp.json())


if __name__ == "__main__":
    unittest.main()
