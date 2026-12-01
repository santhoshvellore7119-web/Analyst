"""
Evaluates PitchIQ CommentaryIntelligenceParser against tests/fixtures/commentary_labelled.jsonl.
Reports per-field accuracy and wrong-zone error rate across dev (150), holdout (60), and all (210) lines.
Targets: >= 90% correct zone, <= 2% wrong-zone errors.
"""

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pitchiq.engine.commentary_parser import commentary_parser

FIXTURE_PATH = os.path.join(REPO_ROOT, "tests", "fixtures", "commentary_labelled.jsonl")

FIELDS = ["shot_zone", "shot_type", "pitch_length", "pitch_line", "fielder_involved", "dismissal_kind"]


def evaluate_split(records, name: str) -> dict:
    total = len(records)
    if total == 0:
        return {}

    field_correct = {f: 0 for f in FIELDS}
    zone_labelled = 0
    zone_labelled_correct = 0
    wrong_zone_errors = 0
    false_positives = []

    for rec in records:
        pred = commentary_parser.parse(rec["text"])
        for f in FIELDS:
            if pred.get(f) == rec.get(f):
                field_correct[f] += 1

        true_z = rec.get("shot_zone")
        pred_z = pred.get("shot_zone")
        if true_z is not None:
            zone_labelled += 1
            if pred_z == true_z:
                zone_labelled_correct += 1
        if pred_z is not None and pred_z != true_z:
            wrong_zone_errors += 1
            false_positives.append((rec["text"], true_z, pred_z))

    metrics = {
        "split": name,
        "count": total,
        "per_field_accuracy": {f: round(field_correct[f] / total * 100.0, 2) for f in FIELDS},
        "zone_recall_accuracy_pct": round(zone_labelled_correct / max(1, zone_labelled) * 100.0, 2),
        "zone_overall_accuracy_pct": round(field_correct["shot_zone"] / total * 100.0, 2),
        "wrong_zone_errors": wrong_zone_errors,
        "wrong_zone_error_rate_pct": round(wrong_zone_errors / total * 100.0, 2),
        "examples_wrong_zone": false_positives[:5],
    }
    return metrics


def main():
    with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    dev_rows = [r for r in rows if r.get("split") == "dev"]
    holdout_rows = [r for r in rows if r.get("split") == "holdout"]

    dev_m = evaluate_split(dev_rows, "dev")
    hold_m = evaluate_split(holdout_rows, "holdout")
    all_m = evaluate_split(rows, "all")

    for m in (dev_m, hold_m, all_m):
        print(f"=== {m['split'].upper()} ({m['count']} lines) ===")
        print(f"  Zone Overall Accuracy: {m['zone_overall_accuracy_pct']}% | Labelled Zone Accuracy: {m['zone_recall_accuracy_pct']}%")
        print(f"  Wrong-Zone Errors:     {m['wrong_zone_errors']} / {m['count']} ({m['wrong_zone_error_rate_pct']}%)")
        print(f"  Per-Field Accuracy:    {m['per_field_accuracy']}")
        if m["examples_wrong_zone"]:
            print(f"  Wrong-Zone Samples:    {m['examples_wrong_zone']}")

    gate_ok = (
        hold_m["zone_recall_accuracy_pct"] >= 90.0
        and hold_m["wrong_zone_error_rate_pct"] <= 2.0
    )
    print(f"\nHoldout Gate (>=90% correct zone, <=2% wrong-zone errors): {'PASS' if gate_ok else 'FAIL'}")
    sys.exit(0 if gate_ok else 1)


if __name__ == "__main__":
    main()
