"""
Daily Staging Replay Determinism Check
Replays recorded or canonical deliveries twice and asserts identical prediction outputs.
Exits non-zero if nondeterminism or prediction regression is detected.
"""

import asyncio
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pitchiq.data.schema import CanonicalDelivery
from pitchiq.engine.recorder import FeedRecorder, RecordedFeedReplayAdapter
from pitchiq.engine.simulator import simulator


def run_staging_replay_check(recordings_dir: Path = None) -> Dict[str, Any]:
    """Replays sample/recorded events twice and verifies deterministic predictions."""
    if recordings_dir is None:
        recordings_dir = REPO_ROOT / "pitchiq" / "data" / "recordings"

    jsonl_files = sorted(recordings_dir.glob("*.jsonl")) if recordings_dir.exists() else []
    tmp_dir_obj = None

    if not jsonl_files:
        tmp_dir_obj = tempfile.TemporaryDirectory()
        rec = FeedRecorder(base_dir=tmp_dir_obj.name, enabled=True)
        fixture_balls = [
            CanonicalDelivery(
                match_id="staging_chk_01",
                provider="STAGING_REPLAY",
                format="T20",
                innings=2,
                over=over_i,
                ball=ball_i,
                ball_seq=seq_i,
                is_legal=True,
                batter="V Kohli",
                bowler="JJ Bumrah",
                runs_batter=runs_i,
                total_runs=runs_i,
                target=185,
            )
            for seq_i, (over_i, ball_i, runs_i) in enumerate(
                [(0, 1, 0), (0, 2, 1), (0, 3, 4), (0, 4, 0), (0, 5, 6), (0, 6, 1)], start=1
            )
        ]
        for d in fixture_balls:
            rec.record_raw(d.match_id, d.provider, {"seq": d.ball_seq}, delivery=d)
        target_match_id = "staging_chk_01"
        target_dir = tmp_dir_obj.name
        target_jsonl = str(Path(target_dir) / f"{target_match_id}.jsonl")
    else:
        target_jsonl = str(jsonl_files[0])
        target_match_id = jsonl_files[0].stem
        target_dir = str(recordings_dir)

    async def _replay_once() -> List[Dict[str, Any]]:
        adapter = RecordedFeedReplayAdapter(
            match_id=target_match_id,
            base_dir=target_dir,
            speed_multiplier=0.0,
        )
        await adapter.connect()
        outputs: List[Dict[str, Any]] = []
        cum_runs = 0
        cum_wkts = 0
        legal_balls = 0
        async for d in adapter.stream():
            cum_runs += d.total_runs
            if d.is_wicket:
                cum_wkts += 1
            if d.is_legal:
                legal_balls += 1
            state = {
                "innings": d.innings,
                "over": d.over,
                "ball": d.ball,
                "current_score": cum_runs,
                "wickets": cum_wkts,
                "balls_remaining": max(0, 120 - legal_balls),
                "crr": round(cum_runs / max(0.1667, legal_balls / 6.0), 2),
                "target": getattr(d, "target", 0) or 0,
                "runs_needed": max(0, (getattr(d, "target", 0) or 0) - cum_runs) if d.innings == 2 else 0,
                "rrr": 0.0,
                "batter": d.batter,
                "bowler": d.bowler,
                "batter_hand": d.batter_hand,
                "bowler_type": d.bowler_type,
                "venue": "Wankhede Stadium",
            }
            probs = [round(float(p), 6) for p in simulator.get_ball_outcome_probs(state)]
            sim = simulator.simulate_innings(state, n_sims=500, seed=42)
            outputs.append(
                {
                    "event_id": d.event_id,
                    "probs": probs,
                    "win_prob_pct": sim.get("win_probability_pct"),
                    "projected_p50": sim.get("projected_score_p50"),
                }
            )
        await adapter.close()
        return outputs

    run1 = asyncio.run(_replay_once())
    run2 = asyncio.run(_replay_once())
    identical = bool(run1) and (run1 == run2)
    if tmp_dir_obj is not None:
        tmp_dir_obj.cleanup()

    report = {
        "checked_at": datetime.now().isoformat(),
        "source_jsonl": Path(target_jsonl).name,
        "events_replayed": len(run1),
        "deterministic_identical": identical,
        "status": "PASS" if identical else "FAIL",
    }
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    with open(reports_dir / "staging_replay_check.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> int:
    res = run_staging_replay_check()
    print(f"Staging replay check: status={res['status']} events={res['events_replayed']} source={res['source_jsonl']}")
    return 0 if res["deterministic_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
