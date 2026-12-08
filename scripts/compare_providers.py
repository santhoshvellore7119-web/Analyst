"""Compare live feed provider reliability from recorded JSONL streams."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_RECORDINGS_DIR = REPO_ROOT / "pitchiq" / "data" / "recordings"


def summarize_recordings(recordings_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Aggregates delivery counts, ball coverage, p95 delay, and scorecard mismatches by provider."""
    files = sorted(recordings_dir.glob("*.jsonl")) if recordings_dir.exists() else []
    by_provider: Dict[str, Dict[str, Any]] = {}

    for fp in files:
        parts = fp.stem.split("_", 1)
        fallback_provider = parts[0].upper() if parts else "UNKNOWN"
        fallback_match = parts[1] if len(parts) > 1 else fp.stem

        seen_events_by_match: Dict[str, set] = defaultdict(set)
        delays: List[float] = []
        fracs_by_match: Dict[str, float] = {}
        mismatches_by_match: Dict[str, int] = {}
        provider_id = fallback_provider
        records = 0

        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                records += 1
                provider_id = str(rec.get("provider_id") or fallback_provider).upper()
                match_id = str(rec.get("match_id") or fallback_match)
                delivery = rec.get("canonical_delivery") or {}
                if isinstance(delivery, dict) and delivery.get("event_id"):
                    seen_events_by_match[match_id].add(delivery["event_id"])
                if rec.get("delay_ms") is not None:
                    delays.append(float(rec["delay_ms"]))
                tel = rec.get("telemetry") or {}
                if isinstance(tel, dict):
                    if tel.get("fraction_balls_delivered") is not None:
                        fracs_by_match[match_id] = max(
                            fracs_by_match.get(match_id, 0.0), float(tel["fraction_balls_delivered"])
                        )
                    if tel.get("scorecard_mismatches") is not None:
                        mismatches_by_match[match_id] = max(
                            mismatches_by_match.get(match_id, 0), int(tel["scorecard_mismatches"])
                        )

        bucket = by_provider.setdefault(
            provider_id,
            {
                "provider_id": provider_id,
                "files": 0,
                "matches": 0,
                "records": 0,
                "deliveries": 0,
                "delays_ms": [],
                "match_fractions": [],
                "scorecard_mismatches": 0,
            },
        )
        bucket["files"] += 1
        bucket["records"] += records
        bucket["matches"] += max(1, len(seen_events_by_match))
        bucket["deliveries"] += sum(len(s) for s in seen_events_by_match.values())
        bucket["delays_ms"].extend(delays)
        if fracs_by_match:
            bucket["match_fractions"].extend(fracs_by_match.values())
        elif seen_events_by_match:
            bucket["match_fractions"].append(1.0)
        bucket["scorecard_mismatches"] += sum(mismatches_by_match.values())

    summary: Dict[str, Dict[str, Any]] = {}
    for pid, b in sorted(by_provider.items()):
        ds = sorted(b["delays_ms"])
        p95 = ds[min(len(ds) - 1, int(0.95 * (len(ds) - 1)))] if ds else None
        fracs = b["match_fractions"]
        avg_frac = round(sum(fracs) / len(fracs), 4) if fracs else 0.0
        summary[pid] = {
            "provider_id": pid,
            "files": b["files"],
            "matches": b["matches"],
            "records": b["records"],
            "deliveries": b["deliveries"],
            "fraction_balls_delivered": avg_frac,
            "delay_p95_ms": round(p95, 2) if p95 is not None else None,
            "scorecard_mismatches": b["scorecard_mismatches"],
        }
    return summary


def format_table(summary: Dict[str, Dict[str, Any]]) -> str:
    if not summary:
        return "No JSONL provider recordings found."
    header = (
        f"{'Provider':<14} {'Matches':>7} {'Deliveries':>10} "
        f"{'BallFrac':>9} {'Delay p95 (ms)':>15} {'Mismatches':>11}"
    )
    lines = [header, "-" * len(header)]
    for pid, row in summary.items():
        delay_str = f"{row['delay_p95_ms']:.1f}" if row["delay_p95_ms"] is not None else "n/a"
        lines.append(
            f"{pid:<14} {row['matches']:>7} {row['deliveries']:>10} "
            f"{row['fraction_balls_delivered']:>9.3f} {delay_str:>15} {row['scorecard_mismatches']:>11}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare recorded cricket feed providers.")
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=DEFAULT_RECORDINGS_DIR,
        help="Directory containing <PROVIDER>_<match_id>.jsonl files",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args()

    summary = summarize_recordings(args.recordings_dir)
    if args.json:
        print(json.dumps({"recordings_dir": str(args.recordings_dir), "providers": summary}, indent=2))
    else:
        print(f"Recordings directory: {args.recordings_dir}")
        print(format_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
